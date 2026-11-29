// The scalar-seeded MT19937 and masked integer draws used by NumPy RandomState.
const STATE_LEN: usize = 624;
const PERIOD: usize = 397;
const SEED_MAX: u32 = i32::MAX as u32 - 1;

pub(super) struct RandomState {
    words: [u32; STATE_LEN],
    index: usize,
}

impl RandomState {
    pub(super) fn new(seed: u32) -> Self {
        let mut words = [0; STATE_LEN];
        words[0] = seed;
        for index in 1..STATE_LEN {
            let previous = words[index - 1];
            words[index] = 1_812_433_253_u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(index as u32);
        }
        Self {
            words,
            index: STATE_LEN,
        }
    }

    fn next_word(&mut self) -> u32 {
        if self.index == STATE_LEN {
            for index in 0..STATE_LEN {
                let bits = self.words[index] & 0x8000_0000
                    | self.words[(index + 1) % STATE_LEN] & 0x7fff_ffff;
                let odd = 0_u32.wrapping_sub(bits & 1) & 0x9908_b0df;
                self.words[index] = self.words[(index + PERIOD) % STATE_LEN] ^ (bits >> 1) ^ odd;
            }
            self.index = 0;
        }
        let mut word = self.words[self.index];
        self.index += 1;
        word ^= word >> 11;
        word ^= (word << 7) & 0x9d2c_5680;
        word ^= (word << 15) & 0xefc6_0000;
        word ^ (word >> 18)
    }

    fn at_most(&mut self, maximum: u32) -> u32 {
        if maximum == 0 {
            return 0;
        }
        let mask = u32::MAX >> maximum.leading_zeros();
        loop {
            let value = self.next_word() & mask;
            if value <= maximum {
                return value;
            }
        }
    }

    pub(super) fn tree_seed(&mut self) -> u32 {
        self.at_most(SEED_MAX)
    }
}

pub(super) fn bootstrap_counts(seed: u32, rows: usize) -> Vec<u32> {
    let mut rng = RandomState::new(seed);
    let mut counts = vec![0; rows];
    for _ in 0..rows {
        let row = rng.at_most((rows - 1) as u32);
        counts[row as usize] += 1;
    }
    counts
}
