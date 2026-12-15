use super::*;

struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl<E, const HISTORY_CAPACITY: usize> ShogiAI<E, HISTORY_CAPACITY>
where
    E: Evaluator + Clone + Send + Sync + 'static,
{
    pub fn search_parallel(
        &mut self,
        position: &mut Position,
        limits: SearchLimits,
        threads: usize,
    ) -> SearchOutcome {
        if limits.max_nodes.is_some() && resolve_search_threads(threads) != 1 {
            self.last_search_failed = true;
            return self.search_outcome(None);
        }
        let best_move = self.find_best_move_parallel_internal(
            position,
            limits.max_depth,
            limits.time_limit_ms(),
            limits.max_nodes,
            threads,
        );
        self.search_outcome(best_move)
    }

    pub fn find_best_move_parallel(
        &mut self,
        position: &mut Position,
        max_depth: u8,
        time_limit_ms: Option<u64>,
        threads: usize,
    ) -> Option<Move> {
        self.search_parallel(
            position,
            SearchLimits::from_millis(max_depth, time_limit_ms),
            threads,
        )
        .best_move()
    }

    fn find_best_move_parallel_internal(
        &mut self,
        position: &mut Position,
        max_depth: u8,
        time_limit_ms: Option<u64>,
        node_limit: Option<u64>,
        threads: usize,
    ) -> Option<Move> {
        let threads = resolve_search_threads(threads);
        let root_position = position.clone();
        let fallback_move = position.legal_moves().first().copied();
        self.last_search_failed = false;

        if threads == 1 {
            if matches!(&self.transposition_table, TranspositionTable::Shared(_)) {
                self.transposition_table = TranspositionTable::local(self.selective_search);
            }
            return match catch_unwind(AssertUnwindSafe(|| {
                self.find_best_move_with_root_offset(
                    position,
                    max_depth,
                    time_limit_ms,
                    node_limit,
                    0,
                    true,
                )
            })) {
                Ok(best_move) => best_move,
                Err(_) => {
                    *position = root_position;
                    self.recover_from_search_failure(position);
                    fallback_move
                }
            };
        }

        let shared_tt = match &self.transposition_table {
            TranspositionTable::Shared(table) => table.clone(),
            TranspositionTable::Local(_) | TranspositionTable::Clustered(_) => {
                let table = Arc::new(SharedTranspositionTable::new());
                self.transposition_table = TranspositionTable::Shared(table.clone());
                table
            }
        };
        let owns_stop_signal = self.stop_signal.is_none();
        let stop_signal = self
            .stop_signal
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        if owns_stop_signal {
            self.stop_signal = Some(stop_signal.clone());
        }

        let evaluator = self.evaluator.clone();
        let generation = self.search_generation;
        let report_workers = self.observer.is_some();
        let game_history = self.sennichite_detector.clone();

        let parallel_result = catch_unwind(AssertUnwindSafe(|| {
            thread::scope(|scope| {
                let _stop_on_drop = StopOnDrop(stop_signal.clone());
                let mut handles = Vec::with_capacity(threads - 1);
                let mut worker_failed = false;
                for worker_id in 1..threads {
                    let evaluator = evaluator.clone();
                    let table = shared_tt.clone();
                    let worker_stop_signal = stop_signal.clone();
                    let worker_history = game_history.clone();
                    let mut worker_position = root_position.clone();
                    let counter = report_workers.then(|| {
                        let counter = Arc::new(AtomicU64::new(0));
                        self.helper_counts.push(counter.clone());
                        counter
                    });
                    match thread::Builder::new()
                        .stack_size(SEARCH_THREAD_STACK_BYTES)
                        .spawn_scoped(scope, move || {
                            let mut worker = ShogiAI::with_transposition_table(
                                evaluator,
                                Some(table),
                                generation,
                            );
                            worker.sennichite_detector = worker_history;
                            worker.set_emit_info(false);
                            worker.publish_nodes = counter;
                            worker.set_stop_signal(Some(worker_stop_signal.clone()));
                            let worker_result = catch_unwind(AssertUnwindSafe(|| {
                                worker.find_best_move_with_root_offset(
                                    &mut worker_position,
                                    max_depth,
                                    time_limit_ms,
                                    node_limit,
                                    worker_id,
                                    false,
                                )
                            }));
                            match worker_result {
                                Ok(best_move) => {
                                    if let Some(counter) = &worker.publish_nodes {
                                        counter.store(worker.nodes_searched, Ordering::Relaxed);
                                    }
                                    Ok((best_move, worker))
                                }
                                Err(_) => {
                                    worker_stop_signal.store(true, Ordering::Relaxed);
                                    Err(())
                                }
                            }
                        }) {
                        Ok(handle) => handles.push(handle),
                        Err(_) => {
                            worker_failed = true;
                            stop_signal.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                }

                let main_result = catch_unwind(AssertUnwindSafe(|| {
                    self.find_best_move_with_root_offset(
                        position,
                        max_depth,
                        time_limit_ms,
                        node_limit,
                        0,
                        true,
                    )
                }));
                stop_signal.store(true, Ordering::Relaxed);

                for handle in handles {
                    match handle.join() {
                        Ok(Ok((_worker_move, worker))) => self.absorb_statistics(&worker),
                        Ok(Err(())) | Err(_) => worker_failed = true,
                    }
                }

                if worker_failed {
                    self.transposition_table.clear();
                    self.last_search_failed = true;
                }

                match main_result {
                    Ok(main_move) => main_move,
                    Err(_) => {
                        *position = root_position.clone();
                        self.recover_from_search_failure(position);
                        fallback_move
                    }
                }
            })
        }));

        // After joining, search_stats already contains each worker exactly once.
        self.helper_counts.clear();
        if owns_stop_signal {
            self.stop_signal = None;
        }

        match parallel_result {
            Ok(best_move) => best_move,
            Err(_) => {
                *position = root_position;
                self.recover_from_search_failure(position);
                fallback_move
            }
        }
    }
}

pub fn resolve_search_threads(requested: usize) -> usize {
    if requested == 0 {
        thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(256)
    } else {
        requested.clamp(1, 256)
    }
}
