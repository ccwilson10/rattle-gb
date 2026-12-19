#![allow(dead_code)]

mod cart;
mod cpu;
mod machine;
mod ppu;

use cart::Cart;
use cpu::Cpu;
use machine::{FRAME_CYCLES, Machine};
use ppu::{HEIGHT, WIDTH};
use std::slice;

#[derive(Clone)]
struct State {
    cpu: Cpu,
    machine: Machine,
    target: u64,
}

pub struct Emulator {
    state: State,
    start: State,
}

impl State {
    fn new(rom: &[u8], save: &[u8]) -> Result<Self, &'static str> {
        let mut cart = Cart::new(rom.to_vec())?;
        if !save.is_empty() {
            if !cart.battery || cart.ram.len() != save.len() {
                return Err("battery save does not match cartridge RAM");
            }
            cart.ram.copy_from_slice(save);
        }
        Ok(Self {
            cpu: Cpu::after_boot(),
            machine: Machine::new(cart),
            target: 0,
        })
    }
}

// ctypes owns the buffers for each call; each handle belongs to one lane.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_new(
    rom: *const u8,
    rom_len: usize,
    save: *const u8,
    save_len: usize,
    error: *mut u8,
) -> *mut Emulator {
    let (rom, save) = unsafe {
        (
            slice::from_raw_parts(rom, rom_len),
            slice::from_raw_parts(save, save_len),
        )
    };
    match State::new(rom, save) {
        Ok(state) => Box::into_raw(Box::new(Emulator {
            start: state.clone(),
            state,
        })),
        Err(message) => {
            unsafe { error.copy_from_nonoverlapping(message.as_ptr(), message.len()) };
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_free(emulator: *mut Emulator) {
    drop(unsafe { Box::from_raw(emulator) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_snapshot(emulator: *mut Emulator) {
    let emulator = unsafe { &mut *emulator };
    emulator.start.clone_from(&emulator.state);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_reset(emulator: *mut Emulator) {
    let emulator = unsafe { &mut *emulator };
    emulator.state.clone_from(&emulator.start);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_step(emulator: *mut Emulator, buttons: u8, frames: u32) -> i32 {
    advance(&mut unsafe { &mut *emulator }.state, buttons, frames, None)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_step_observed(
    emulator: *mut Emulator, buttons: u8, frames: u32, until_observation: u32,
) -> i32 {
    advance(&mut unsafe { &mut *emulator }.state, buttons, frames, Some(until_observation))
}

fn advance(state: &mut State, buttons: u8, frames: u32, until_observation: Option<u32>) -> i32 {
    state.machine.ppu.render_after = until_observation.map_or(0, |count| {
        (state.target + u64::from(count.max(frames)) * FRAME_CYCLES).saturating_sub(FRAME_CYCLES)
    });
    state.machine.set_buttons(buttons);
    state.target += u64::from(frames) * FRAME_CYCLES;
    while state.machine.cycles < state.target {
        let pc = state.cpu.pc;
        if !state.cpu.step(&mut state.machine, state.target) {
            return i32::from(pc);
        }
    }
    state.machine.serial.clear();
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_frame(emulator: *const Emulator, full: bool, output: *mut u8) {
    let pixels = &unsafe { &*emulator }.state.machine.ppu.pixels;
    if full {
        unsafe { output.copy_from_nonoverlapping(pixels.as_ptr(), WIDTH * HEIGHT) };
    } else {
        let output = unsafe { slice::from_raw_parts_mut(output, WIDTH * HEIGHT / 4) };
        for (y, row) in output.chunks_exact_mut(WIDTH / 2).enumerate() {
            let top = 2 * y * WIDTH;
            for (x, pixel) in row.iter_mut().enumerate() {
                let p = top + 2 * x;
                *pixel = ((u16::from(pixels[p])
                    + u16::from(pixels[p + 1])
                    + u16::from(pixels[p + WIDTH])
                    + u16::from(pixels[p + WIDTH + 1]))
                    / 4) as u8;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_observe(
    emulator: *mut Emulator, buttons: u8, frames: u32, render_last: bool, output: *mut u8,
) -> i32 {
    let held = if buttons == 0 || frames <= 1 { frames } else { frames - 1 };
    let status = {
        let state = &mut unsafe { &mut *emulator }.state;
        let status = advance(state, buttons, held, render_last.then_some(frames));
        if status < 0 && held < frames {
            advance(state, 0, 1, render_last.then_some(1))
        } else {
            status
        }
    };
    if status < 0 {
        let size = WIDTH * HEIGHT / 4;
        unsafe {
            output.add(size).copy_from_nonoverlapping(output, size);
            rg_frame(emulator, false, output);
        }
    }
    status
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rg_ram(emulator: *const Emulator, output: *mut u8) {
    let machine = &unsafe { &*emulator }.state.machine;
    let output = unsafe { slice::from_raw_parts_mut(output, 0x2000) };
    for (offset, byte) in output.iter_mut().enumerate() {
        *byte = machine.peek(0xc000 + offset as u16);
    }
}
