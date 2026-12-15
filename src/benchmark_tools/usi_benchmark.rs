use crate::entering_king::{Declaration, EnteringKingRule};
use anyhow::{anyhow, Context, Result};
use clap::Parser;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use shogi_ai::evaluation::{EngineEvaluator, Evaluator};
use shogi_ai::sennichite::{SennichiteDetector, SennichiteStatus};
use shogi_ai::utils::{parse_usi_move, position_from_sfen_or_usi};
use shogi_core::{Color, Move, Piece};
use shogi_lib::Position;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const HISTORY_CAPACITY: usize = 256;

#[derive(Parser, Debug)]
#[command(about = "Benchmark two USI engine binaries by direct play")]
struct Args {
    #[arg(long)]
    new_engine: PathBuf,
    #[arg(long)]
    baseline_engine: PathBuf,
    #[arg(long, default_value = "./policy_weights_v2.1.0.binary")]
    new_weights: PathBuf,
    #[arg(long, default_value = "./policy_weights_v2.1.0.binary")]
    baseline_weights: PathBuf,
    #[arg(long)]
    new_residual_weights: Option<PathBuf>,
    #[arg(long)]
    baseline_residual_weights: Option<PathBuf>,
    #[arg(long, default_value_t = 1.0)]
    new_residual_scale: f32,
    #[arg(long, default_value_t = 1.0)]
    baseline_residual_scale: f32,
    #[arg(long, default_value_t = 1)]
    new_threads: usize,
    #[arg(long, default_value_t = 1)]
    baseline_threads: usize,
    #[arg(long, default_value = "./taya36.sfen")]
    positions: PathBuf,
    #[arg(long, default_value_t = 20)]
    games: usize,
    #[arg(long, default_value_t = 10)]
    depth: u8,
    #[arg(long, default_value_t = 100)]
    time_limit_ms: u64,
    /// Match rule for both players and the referee.
    #[arg(long, default_value = "NoEnteringKing")]
    entering_king_rule: EnteringKingRule,
    #[arg(long, default_value_t = 200)]
    max_plies: usize,
    #[arg(long, default_value_t = false)]
    adjudicate_at_max_plies: bool,
    #[arg(long, default_value_t = 1)]
    jobs: usize,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long)]
    record_dir: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GameResult {
    NewWin,
    BaselineWin,
    Draw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GameEndReason {
    Resign,
    DeclarationWin,
    DeclarationDraw,
    InvalidDeclaration,
    TryWin,
    IllegalMove,
    RepetitionDraw,
    PerpetualCheckLoss,
    MaxPliesAdjudication,
    MaxPliesDraw,
}

#[derive(Debug)]
struct PlayedGame {
    result: GameResult,
    reason: GameEndReason,
    moves: Vec<String>,
}

struct EngineProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl EngineProcess {
    fn start(
        engine_path: &Path,
        weights_path: &Path,
        residual_weights_path: Option<&Path>,
        residual_scale: f32,
        depth: u8,
        time_limit_ms: u64,
        threads: usize,
        rule: EnteringKingRule,
    ) -> Result<Self> {
        let mut child = Command::new(engine_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("failed to spawn {}", engine_path.display()))?;

        let stdin = child.stdin.take().context("engine stdin is unavailable")?;
        let stdout = child
            .stdout
            .take()
            .context("engine stdout is unavailable")?;
        let mut engine = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        };

        engine.send("usi")?;
        engine.read_until("usiok")?;
        if rule != EnteringKingRule::Disabled {
            engine.send(&format!(
                "setoption name EnteringKingRule value {}",
                rule.option()
            ))?;
        }
        engine.send(&format!(
            "setoption name EvalFile value {}",
            weights_path.display()
        ))?;
        if let Some(residual_weights_path) = residual_weights_path {
            engine.send(&format!(
                "setoption name ResidualEvalFile value {}",
                residual_weights_path.display()
            ))?;
            engine.send(&format!(
                "setoption name ResidualScale value {}",
                residual_scale
            ))?;
        }
        engine.send(&format!("setoption name MaxDepth value {}", depth))?;
        engine.send(&format!(
            "setoption name SearchTimeLimit value {}",
            time_limit_ms
        ))?;
        engine.send(&format!("setoption name Threads value {}", threads))?;
        engine.send("isready")?;
        engine.read_until("readyok")?;

        Ok(engine)
    }

    fn send(&mut self, command: &str) -> Result<()> {
        writeln!(self.stdin, "{}", command)?;
        self.stdin.flush()?;
        Ok(())
    }

    fn read_line(&mut self) -> Result<String> {
        let mut line = String::new();
        let bytes = self.stdout.read_line(&mut line)?;
        if bytes == 0 {
            return Err(anyhow!("engine exited before producing expected output"));
        }
        let line = line.trim().to_string();
        validate_engine_output(&line)?;
        Ok(line)
    }

    fn read_until(&mut self, expected: &str) -> Result<()> {
        loop {
            let line = self.read_line()?;
            if line == expected {
                return Ok(());
            }
        }
    }

    fn bestmove(&mut self, sfen: &str, moves: &[String]) -> Result<String> {
        let command = build_position_command(sfen, moves);
        self.send(&command)?;
        self.send("go")?;

        loop {
            let line = self.read_line()?;
            if let Some(rest) = line.strip_prefix("bestmove ") {
                return rest
                    .split_whitespace()
                    .next()
                    .map(str::to_string)
                    .ok_or_else(|| anyhow!("engine returned an empty bestmove"));
            }
        }
    }

    fn new_game(&mut self) -> Result<()> {
        self.send("usinewgame")
    }
}

fn validate_engine_output(line: &str) -> Result<()> {
    if line.starts_with("info string Error:") || line.contains("Internal search error") {
        return Err(anyhow!("engine reported an error: {line}"));
    }
    let tokens: Vec<_> = line.split_whitespace().collect();
    for window in tokens.windows(3) {
        if window[0] == "score" && window[1] == "cp" {
            let value: f64 = window[2]
                .parse()
                .context("invalid engine centipawn score")?;
            if !value.is_finite() {
                return Err(anyhow!("non-finite engine score"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod output_tests {
    use super::validate_engine_output;

    #[test]
    fn fallback_error_and_nonfinite_score_cannot_be_counted_as_normal_play() {
        assert!(validate_engine_output(
            "info string Internal search error; returning a legal fallback move"
        )
        .is_err());
        assert!(validate_engine_output("info string Error: Evaluation file is not set").is_err());
        assert!(validate_engine_output("info depth 4 score cp NaN").is_err());
        assert!(validate_engine_output("info depth 4 score cp 125").is_ok());
        assert!(validate_engine_output("info depth 4 score mate -3").is_ok());
    }
}

impl Drop for EngineProcess {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn build_position_command(start_position: &str, moves: &[String]) -> String {
    let start_position = start_position.trim();
    let (base, opening_moves) =
        if let Some(opening_moves) = start_position.strip_prefix("startpos moves ") {
            ("startpos".to_string(), Some(opening_moves))
        } else if start_position == "startpos" {
            ("startpos".to_string(), None)
        } else {
            let sfen = start_position
                .strip_prefix("sfen ")
                .unwrap_or(start_position);
            if let Some((sfen, opening_moves)) = sfen.split_once(" moves ") {
                (format!("sfen {}", sfen), Some(opening_moves))
            } else {
                (format!("sfen {}", sfen), None)
            }
        };

    let mut command = format!("position {}", base);
    if opening_moves.is_some() || !moves.is_empty() {
        command.push_str(" moves");
        if let Some(opening_moves) = opening_moves {
            command.push(' ');
            command.push_str(opening_moves);
        }
        if !moves.is_empty() {
            command.push(' ');
            command.push_str(&moves.join(" "));
        }
    }
    command
}

fn load_positions(path: &Path) -> Result<Vec<String>> {
    let content = fs::read_to_string(path)?;
    let positions: Vec<_> = content
        .lines()
        .filter(|line| position_from_sfen_or_usi(line).is_some())
        .map(str::to_string)
        .collect();

    if positions.is_empty() {
        return Err(anyhow!("no valid positions loaded from {}", path.display()));
    }

    Ok(positions)
}

fn load_model(path: &Path) -> Result<EngineEvaluator> {
    EngineEvaluator::new(path, 0.0).map_err(|e| anyhow!("failed to load {}: {}", path.display(), e))
}

fn parse_engine_move(position: &Position, bestmove: &str) -> Option<Move> {
    if bestmove == "resign" {
        return None;
    }

    parse_usi_move(bestmove).map(|mv| match mv {
        Move::Drop { piece, to } => Move::Drop {
            piece: Piece::new(piece.piece_kind(), position.side_to_move()),
            to,
        },
        normal => normal,
    })
}

fn play_game(
    new_engine: &mut EngineProcess,
    baseline_engine: &mut EngineProcess,
    adjudication_model: Option<&EngineEvaluator>,
    start_sfen: &str,
    new_is_black: bool,
    max_plies: usize,
    rule: EnteringKingRule,
) -> Result<PlayedGame> {
    let mut position = position_from_sfen_or_usi(start_sfen)
        .ok_or_else(|| anyhow!("invalid start sfen: {}", start_sfen))?;
    let mut moves = Vec::new();
    let mut detector = SennichiteDetector::<HISTORY_CAPACITY>::new();
    detector.record_position(&position);
    new_engine.new_game()?;
    baseline_engine.new_game()?;

    for _ in 0..max_plies {
        let new_to_move = match position.side_to_move() {
            Color::Black => new_is_black,
            Color::White => !new_is_black,
        };
        let engine = if new_to_move {
            &mut *new_engine
        } else {
            &mut *baseline_engine
        };

        let bestmove = engine.bestmove(start_sfen, &moves)?;
        let winner = |new_won| {
            if new_won {
                GameResult::NewWin
            } else {
                GameResult::BaselineWin
            }
        };
        if bestmove == "win" {
            let (result, reason) = match rule.declaration(&position) {
                Declaration::Win => (winner(new_to_move), GameEndReason::DeclarationWin),
                Declaration::Draw => (GameResult::Draw, GameEndReason::DeclarationDraw),
                Declaration::Invalid => (winner(!new_to_move), GameEndReason::InvalidDeclaration),
            };
            return Ok(PlayedGame {
                result,
                reason,
                moves,
            });
        }
        let Some(mv) = parse_engine_move(&position, &bestmove) else {
            return Ok(PlayedGame {
                result: winner(!new_to_move),
                reason: if bestmove == "resign" {
                    GameEndReason::Resign
                } else {
                    GameEndReason::IllegalMove
                },
                moves,
            });
        };

        if !position.legal_moves().contains(&mv) {
            return Ok(PlayedGame {
                result: winner(!new_to_move),
                reason: GameEndReason::IllegalMove,
                moves,
            });
        }

        let try_win = rule.try_move(&position) == Some(mv);
        let moved_by = position.side_to_move();
        position.do_move(mv);
        moves.push(bestmove);
        detector.record_position_after_move(&position, moved_by);
        if try_win {
            return Ok(PlayedGame {
                result: winner(new_to_move),
                reason: GameEndReason::TryWin,
                moves,
            });
        }

        match detector.check_sennichite(&position) {
            SennichiteStatus::Draw => {
                return Ok(PlayedGame {
                    result: GameResult::Draw,
                    reason: GameEndReason::RepetitionDraw,
                    moves,
                });
            }
            SennichiteStatus::PerpetualCheckLoss { loser } => {
                let loser_is_new = (loser == Color::Black) == new_is_black;
                return Ok(PlayedGame {
                    result: if loser_is_new {
                        GameResult::BaselineWin
                    } else {
                        GameResult::NewWin
                    },
                    reason: GameEndReason::PerpetualCheckLoss,
                    moves,
                });
            }
            SennichiteStatus::None => {}
        }
    }

    if let Some(model) = adjudication_model {
        let score = model.evaluate(&position);
        let score_for_new = match position.side_to_move() {
            Color::Black if new_is_black => score,
            Color::White if !new_is_black => score,
            _ => -score,
        };

        if score_for_new > 0.0 {
            Ok(PlayedGame {
                result: GameResult::NewWin,
                reason: GameEndReason::MaxPliesAdjudication,
                moves,
            })
        } else if score_for_new < 0.0 {
            Ok(PlayedGame {
                result: GameResult::BaselineWin,
                reason: GameEndReason::MaxPliesAdjudication,
                moves,
            })
        } else {
            Ok(PlayedGame {
                result: GameResult::Draw,
                reason: GameEndReason::MaxPliesAdjudication,
                moves,
            })
        }
    } else {
        Ok(PlayedGame {
            result: GameResult::Draw,
            reason: GameEndReason::MaxPliesDraw,
            moves,
        })
    }
}

fn write_game_record(
    record_dir: &Path,
    game_index: usize,
    new_is_black: bool,
    start_sfen: &str,
    game: &PlayedGame,
) -> Result<()> {
    let side_label = if new_is_black { "black" } else { "white" };
    let result_label = format!("{:?}", game.result);
    let path = record_dir.join(format!(
        "game_{:03}_new_{}_{}.usi",
        game_index + 1,
        side_label,
        result_label
    ));

    let mut content = String::new();
    content.push_str(&format!("result {:?}\n", game.result));
    content.push_str(&format!("reason {:?}\n", game.reason));
    content.push_str(&format!("new_as {}\n", side_label));
    content.push_str(&format!("start_sfen {}\n", start_sfen));
    content.push_str(&build_position_command(start_sfen, &game.moves));
    content.push('\n');

    fs::write(path, content)?;
    Ok(())
}

fn wilson_interval(successes: usize, trials: usize, z: f64) -> Option<(f64, f64)> {
    if trials == 0 {
        return None;
    }

    let n = trials as f64;
    let p = successes as f64 / n;
    let z2 = z * z;
    let denominator = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denominator;
    let margin = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt() / denominator;
    Some((center - margin, center + margin))
}

fn total_score_interval(
    new_wins: usize,
    baseline_wins: usize,
    draws: usize,
    z: f64,
) -> Option<(f64, f64)> {
    let games = new_wins + baseline_wins + draws;
    if games == 0 {
        return None;
    }

    let n = games as f64;
    let mean = (new_wins as f64 + draws as f64 * 0.5) / n;
    let second_moment = (new_wins as f64 + draws as f64 * 0.25) / n;
    let variance = (second_moment - mean * mean).max(0.0);
    let margin = z * (variance / n).sqrt();
    Some(((mean - margin).max(0.0), (mean + margin).min(1.0)))
}

pub fn run() -> Result<()> {
    let args = Args::parse();
    if args.games == 0 {
        return Err(anyhow!("--games must be greater than zero"));
    }
    if args.jobs == 0 {
        return Err(anyhow!("--jobs must be greater than zero"));
    }
    let mut positions = load_positions(&args.positions)?;
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    positions.shuffle(&mut rng);
    let adjudication_model = if args.adjudicate_at_max_plies {
        Some(load_model(&args.baseline_weights)?)
    } else {
        None
    };

    let mut new_wins = 0usize;
    let mut baseline_wins = 0usize;
    let mut draws = 0usize;

    if let Some(record_dir) = &args.record_dir {
        fs::create_dir_all(record_dir)?;
    }

    let play_one = |game_index: usize| -> Result<(usize, bool, String, PlayedGame)> {
        let start_sfen = positions[(game_index / 2) % positions.len()].clone();
        let new_is_black = game_index % 2 == 0;
        {
            let mut stdout = io::stdout().lock();
            writeln!(
                stdout,
                "game {:>3}/{:>3}: started (new as {})",
                game_index + 1,
                args.games,
                if new_is_black { "black" } else { "white" }
            )?;
            stdout.flush()?;
        }
        let mut new_engine = EngineProcess::start(
            &args.new_engine,
            &args.new_weights,
            args.new_residual_weights.as_deref(),
            args.new_residual_scale,
            args.depth,
            args.time_limit_ms,
            args.new_threads,
            args.entering_king_rule,
        )?;
        let mut baseline_engine = EngineProcess::start(
            &args.baseline_engine,
            &args.baseline_weights,
            args.baseline_residual_weights.as_deref(),
            args.baseline_residual_scale,
            args.depth,
            args.time_limit_ms,
            args.baseline_threads,
            args.entering_king_rule,
        )?;
        let result = play_game(
            &mut new_engine,
            &mut baseline_engine,
            adjudication_model.as_ref(),
            &start_sfen,
            new_is_black,
            args.max_plies,
            args.entering_king_rule,
        )?;
        if let Some(record_dir) = &args.record_dir {
            write_game_record(record_dir, game_index, new_is_black, &start_sfen, &result)?;
        }
        {
            let mut stdout = io::stdout().lock();
            writeln!(
                stdout,
                "game {:>3}/{:>3}: {:?} by {:?} (new as {})",
                game_index + 1,
                args.games,
                result.result,
                result.reason,
                if new_is_black { "black" } else { "white" }
            )?;
            stdout.flush()?;
        }
        Ok((game_index, new_is_black, start_sfen, result))
    };

    let mut results: Vec<_> = if args.jobs == 1 {
        (0..args.games).map(play_one).collect::<Result<Vec<_>>>()?
    } else {
        ThreadPoolBuilder::new()
            .num_threads(args.jobs)
            .build()?
            .install(|| {
                (0..args.games)
                    .into_par_iter()
                    .map(play_one)
                    .collect::<Result<Vec<_>>>()
            })?
    };
    results.sort_by_key(|(game_index, _, _, _)| *game_index);
    for (_, _, _, game) in results {
        match game.result {
            GameResult::NewWin => new_wins += 1,
            GameResult::BaselineWin => baseline_wins += 1,
            GameResult::Draw => draws += 1,
        }
    }

    let decisive_games = new_wins + baseline_wins;
    let decisive_rate = if decisive_games == 0 {
        0.0
    } else {
        new_wins as f64 / decisive_games as f64
    };
    let total_score = new_wins as f64 + draws as f64 * 0.5;
    let total_rate = total_score / args.games as f64;

    println!("new wins: {}", new_wins);
    println!("baseline wins: {}", baseline_wins);
    println!("draws: {}", draws);
    println!("new decisive win rate: {:.2}%", decisive_rate * 100.0);
    println!("new total score rate: {:.2}%", total_rate * 100.0);
    if let Some((low, high)) = wilson_interval(new_wins, decisive_games, 1.96) {
        println!(
            "decisive win rate 95% CI: {:.2}%..{:.2}%",
            low * 100.0,
            high * 100.0
        );
    }
    if let Some((low, high)) = total_score_interval(new_wins, baseline_wins, draws, 1.96) {
        println!(
            "total score rate 95% CI: {:.2}%..{:.2}%",
            low * 100.0,
            high * 100.0
        );
    }

    Ok(())
}
