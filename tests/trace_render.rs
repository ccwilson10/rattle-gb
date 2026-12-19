mod cart {
    include!("../build/trace-src/cart.rs");
}
mod cpu {
    include!("../build/trace-src/cpu.rs");
}
mod machine {
    include!("../build/trace-src/machine.rs");
}
mod ppu {
    include!("../build/trace-src/ppu.rs");

    impl Ppu {
        pub fn clear_render_bookkeeping(&mut self) {
            self.render_after = 0;
            self.pixels.fill(0);
            self.drawing.fill(0);
        }
    }
}

use std::hash::{DefaultHasher, Hash, Hasher};
use cart::Cart;
use cpu::{Bus, Cpu};
use machine::{Machine, FRAME_CYCLES};

struct CycleBus<'a>(&'a mut Machine);

impl Bus for CycleBus<'_> {
    fn read(&mut self, addr: u16) -> u8 {
        self.0.read(addr)
    }
    fn write(&mut self, addr: u16, value: u8) {
        self.0.write(addr, value);
    }
    fn idle(&mut self) {
        self.0.idle();
    }
    fn pending(&self) -> u8 {
        self.0.pending()
    }
    fn acknowledge(&mut self, mask: u8) {
        self.0.acknowledge(mask);
    }
}

fn hash(cpu: &Cpu, machine: &impl Hash) -> u64 {
    let mut state = DefaultHasher::new();
    cpu.hash(&mut state);
    machine.hash(&mut state);
    state.finish()
}

fn main() {
    for path in std::env::args().skip(1) {
        let cart = Cart::new(std::fs::read(&path).unwrap()).unwrap();
        let mut reference = Machine::new(cart.clone());
        let mut candidate = Machine::new(cart);
        let mut cpu = Cpu::after_boot();
        let mut other_cpu = cpu.clone();
        let mut frame = 0;
        let mut observed = 0;
        for skip in [1, 8, 17, 2, 8, 3].into_iter().cycle().take(150) {
            candidate.ppu.render_after = (frame + skip - 1) * FRAME_CYCLES;
            for n in 1..=skip {
                frame += 1;
                let button = if n == skip { 0 } else { ((frame * 123) >> 5) as u8 };
                let target = frame * FRAME_CYCLES;
                reference.set_buttons(button);
                candidate.set_buttons(button);
                while reference.cycles < target {
                    assert!(cpu.step(&mut CycleBus(&mut reference), target), "invalid opcode at {:04x}", cpu.pc);
                }
                while candidate.cycles < target {
                    assert!(other_cpu.step(&mut candidate, target), "invalid opcode at {:04x}", other_cpu.pc);
                }
                let mut expected = reference.clone();
                expected.ppu.clear_render_bookkeeping();
                let mut actual = candidate.clone();
                actual.ppu.clear_render_bookkeeping();
                assert_eq!(hash(&cpu, &expected), hash(&other_cpu, &actual), "{path} state at {frame}");
                if n == skip {
                    assert!(reference.ppu.pixels == candidate.ppu.pixels, "{path} pixels at {frame}");
                    observed += 1;
                }
            }
        }
        println!("PASS {path}: {frame} identical per-frame CPU/machine state hashes, {observed} identical observed framebuffers");
    }
}
