use shogi_core::Move;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

pub(super) const TRANSPOSITION_TABLE_MAX_ENTRIES: usize = 1_000_000;
const SHARED_TT_SHARDS: usize = 4096;
const SHARED_TT_ENTRIES_PER_SHARD: usize = TRANSPOSITION_TABLE_MAX_ENTRIES / SHARED_TT_SHARDS + 1;

/// トランスポジションテーブルに格納する評価値の種類
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum NodeType {
    Exact,
    LowerBound,
    UpperBound,
}

/// トランスポジションテーブルのエントリ
#[derive(Clone, Copy, Debug)]
pub(super) struct TranspositionEntry {
    pub(super) score: f32,
    pub(super) depth: u8,
    pub(super) node_type: NodeType,
    pub(super) best_move: Option<Move>,
    pub(super) generation: u32,
}

pub(super) struct SharedTranspositionTable {
    shards: Box<[RwLock<HashMap<u64, TranspositionEntry>>]>,
}

impl SharedTranspositionTable {
    pub(super) fn new() -> Self {
        let shards = (0..SHARED_TT_SHARDS)
            .map(|_| RwLock::new(HashMap::with_capacity(SHARED_TT_ENTRIES_PER_SHARD)))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { shards }
    }

    #[inline]
    fn shard_index(hash: u64) -> usize {
        (hash as usize) & (SHARED_TT_SHARDS - 1)
    }

    pub(super) fn get(&self, hash: u64) -> Option<TranspositionEntry> {
        let shard = self.shards[Self::shard_index(hash)]
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        shard.get(&hash).copied()
    }

    pub(super) fn insert(&self, hash: u64, entry: TranspositionEntry) {
        let mut shard = self.shards[Self::shard_index(hash)]
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !shard.contains_key(&hash) && shard.len() >= SHARED_TT_ENTRIES_PER_SHARD {
            let replacement = shard
                .iter()
                .take(8)
                .min_by_key(|(_, candidate)| {
                    (candidate.generation == entry.generation, candidate.depth)
                })
                .map(|(&key, _)| key);
            if let Some(key) = replacement {
                shard.remove(&key);
            }
        }
        shard.insert(hash, entry);
    }

    pub(super) fn clear(&self) {
        for shard in &self.shards {
            shard
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clear();
        }
    }
}

type TranspositionCluster = [Option<(u64, TranspositionEntry)>; 2];

pub(super) struct ClusteredTranspositionTable {
    clusters: Box<[TranspositionCluster]>,
    occupied: usize,
}

impl ClusteredTranspositionTable {
    pub(super) fn new() -> Self {
        Self {
            occupied: 0,
            clusters: vec![[None; 2]; 1 << 18].into_boxed_slice(),
        }
    }

    fn index(&self, hash: u64) -> usize {
        (hash ^ (hash >> 32)) as usize & (self.clusters.len() - 1)
    }

    fn get(&self, hash: u64) -> Option<TranspositionEntry> {
        self.clusters[self.index(hash)]
            .iter()
            .flatten()
            .find_map(|&(key, entry)| (key == hash).then_some(entry))
    }

    fn insert(&mut self, hash: u64, entry: TranspositionEntry) {
        let index = self.index(hash);
        let cluster = &mut self.clusters[index];
        for (key, old) in cluster.iter_mut().flatten() {
            if *key == hash {
                // An exact result is worth four further plies. Age the old
                // entry by two plies per generation, even on a matching key.
                let worth = |node: TranspositionEntry| {
                    i32::from(node.depth) + 4 * i32::from(node.node_type == NodeType::Exact)
                };
                let age = entry.generation.wrapping_sub(old.generation).min(12);
                if worth(entry) + 2 * age as i32 >= worth(*old) {
                    *old = entry;
                }
                return;
            }
        }
        let by_priority = |slot: &Option<(u64, TranspositionEntry)>| {
            slot.map(|(_, old)| {
                i32::from(old.depth) + 3 * i32::from(old.node_type == NodeType::Exact)
                    - 5 * entry.generation.wrapping_sub(old.generation).min(50) as i32
            })
            .unwrap_or(i32::MIN)
        };
        let victim = usize::from(by_priority(&cluster[1]) < by_priority(&cluster[0]));
        self.occupied += usize::from(cluster[victim].is_none());
        cluster[victim] = Some((hash, entry));
    }

    fn clear(&mut self) {
        self.clusters.fill([None; 2]);
        self.occupied = 0;
    }
}

pub(super) enum TranspositionTable {
    Local(HashMap<u64, TranspositionEntry>),
    Clustered(ClusteredTranspositionTable),
    Shared(Arc<SharedTranspositionTable>),
}

impl TranspositionTable {
    pub(super) fn local(selective_search: bool) -> Self {
        if selective_search {
            Self::Clustered(ClusteredTranspositionTable::new())
        } else {
            Self::Local(HashMap::new())
        }
    }

    pub(super) fn get(&self, hash: u64) -> Option<TranspositionEntry> {
        match self {
            Self::Local(table) => table.get(&hash).copied(),
            Self::Clustered(table) => table.get(hash),
            Self::Shared(table) => table.get(hash),
        }
    }

    pub(super) fn insert(&mut self, hash: u64, entry: TranspositionEntry) {
        match self {
            Self::Local(table) => {
                table.insert(hash, entry);
            }
            Self::Clustered(table) => table.insert(hash, entry),
            Self::Shared(table) => table.insert(hash, entry),
        }
    }

    pub(super) fn clear(&mut self) {
        match self {
            Self::Local(table) => table.clear(),
            Self::Clustered(table) => table.clear(),
            Self::Shared(table) => table.clear(),
        }
    }

    /// Occupied TT slots in per mille. Read shards only when reporting,
    /// never while holding another shard lock or from the insertion path.
    pub(super) fn hashfull(&self) -> u16 {
        let (used, capacity) = match self {
            Self::Local(table) => (table.len(), TRANSPOSITION_TABLE_MAX_ENTRIES),
            Self::Clustered(table) => (table.occupied, table.clusters.len() * 2),
            Self::Shared(table) => {
                let count = table
                    .shards
                    .iter()
                    .map(|shard| shard.read().unwrap_or_else(|e| e.into_inner()).len())
                    .sum::<usize>();
                (count, table.shards.len() * SHARED_TT_ENTRIES_PER_SHARD)
            }
        };
        (used.min(capacity) * 1000 / capacity) as u16
    }

    pub(super) fn local_len(&self) -> Option<usize> {
        match self {
            Self::Local(table) => Some(table.len()),
            Self::Clustered(_) | Self::Shared(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occupancy_is_per_mille_without_double_counting_replacements() {
        let entry = TranspositionEntry {
            generation: 1,
            score: 1.0,
            depth: 1,
            node_type: NodeType::Exact,
            best_move: None,
        };
        let mut table = TranspositionTable::Clustered(ClusteredTranspositionTable {
            clusters: vec![[None; 2]; 2].into_boxed_slice(),
            occupied: 0,
        });
        for (key, used) in [(0, 250), (0, 250), (2, 500), (4, 500), (1, 750), (3, 1000)] {
            table.insert(key, entry);
            assert_eq!(table.hashfull(), used);
        }
        table.clear();
        assert_eq!(table.hashfull(), 0);
        for mut table in [
            TranspositionTable::local(false),
            TranspositionTable::Shared(Arc::new(SharedTranspositionTable::new())),
        ] {
            for key in 0..1500 {
                table.insert(key, entry);
                table.insert(key, entry);
            }
            assert_eq!(table.hashfull(), 1);
            table.clear();
            assert_eq!(table.hashfull(), 0);
        }
    }
}
