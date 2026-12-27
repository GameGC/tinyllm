//! One allocation per adapter. Graphs capture the address of the step buffer, which supplies
//! fresh pointers to the weights and scratch space at every replay.

use super::{Arg, CudaBackend, Pointer, Precision, StepPointers};
use crate::lora::{LoraAdapter, Module};
use anyhow::{Result, ensure};

/// Each stacked matrix's consecutive projections, in the order of Module::ALL.
const TARGETS: [&[Module]; 4] = [
    &[Module::Q, Module::K, Module::V],
    &[Module::O],
    &[Module::Gate, Module::Up],
    &[Module::Down],
];

/// Matches LoraPart in kernels.cu. An absent projection has width and rank zero.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Part {
    offset: u64,
    rank: u32,
    first_rank: u32,
    first_out: u32,
    width: u32,
}

/// The table at the start of one adapter's allocation, followed by just its weights.
struct Packed {
    parts: Vec<Part>,
    weights: Vec<f32>,
    /// Which (layer, stacked matrix) pairs need the two LoRA kernels.
    targets: Vec<(usize, usize)>,
    /// Largest sum of ranks of any one stacked matrix.
    stride: usize,
}

impl Packed {
    fn new(
        adapter: &LoraAdapter,
        shape: impl Fn(Module) -> (usize, usize),
        residual: f32,
    ) -> Result<Self> {
        let mut parts = vec![Part::default(); adapter.layers.len() * Module::ALL.len()];
        let header = size_of_val(parts.as_slice()) / 4;
        let elements = adapter
            .layers
            .iter()
            .flatten()
            .flatten()
            .map(|p| p.a.len() + p.b.len())
            .sum();
        let mut weights = Vec::with_capacity(elements);
        let mut targets = Vec::new();
        let mut stride = 0;
        for (l, layer) in adapter.layers.iter().enumerate() {
            for (target, modules) in TARGETS.iter().enumerate() {
                let (mut first_rank, mut first_out) = (0, 0);
                for &module in *modules {
                    let (input, out) = shape(module);
                    if let Some(pair) = &layer[module as usize] {
                        let rank = pair.rank;
                        ensure!(
                            rank > 0 && pair.a.len() == rank * input && pair.b.len() == rank * out,
                            "{}: wrong LoRA shape for layer {l}, {module:?}",
                            adapter.name
                        );
                        parts[l * Module::ALL.len() + module as usize] = Part {
                            offset: (header + weights.len()) as u64,
                            rank: rank.try_into()?,
                            first_rank: first_rank.try_into()?,
                            first_out: first_out.try_into()?,
                            width: out.try_into()?,
                        };
                        weights.extend_from_slice(&pair.a);
                        // B is transposed so neighboring threads read neighboring outputs.
                        let scale = match module {
                            Module::O | Module::Down => residual,
                            _ => 1.0,
                        };
                        for j in 0..rank {
                            weights.extend(pair.b[j..].iter().step_by(rank).map(|v| v * scale));
                        }
                        first_rank += rank;
                    }
                    first_out += out;
                }
                if first_rank > 0 {
                    targets.push((l, target));
                    stride = stride.max(first_rank);
                }
            }
        }
        ensure!(stride > 0, "{}: no LoRA weights", adapter.name);
        Ok(Self {
            parts,
            weights,
            targets,
            stride,
        })
    }
}

struct Resident {
    data: Pointer,
    targets: Vec<(usize, usize)>,
}

#[derive(Default)]
pub(super) struct Lora {
    /// Adapter numbers are permanent, starting at 1. Unloading leaves a hole.
    adapters: Vec<Option<Resident>>,
    /// Number of adapters using each stacked matrix. Only transitions to or from zero
    /// change which kernel launches are recorded.
    users: Vec<[u16; 4]>,
    hidden: Pointer,
    stride: usize,
}

impl Lora {
    /// Append a LoraRow, two 64-bit device addresses, to the step buffer.
    pub(super) fn append_row(&self, words: &mut Vec<u32>, number: u16, row: usize) {
        if number == 0 {
            words.extend([0; 4]);
            return;
        }
        let adapter = self.adapters[number as usize - 1]
            .as_ref()
            .expect("adapter unloaded");
        for address in [adapter.data, self.hidden.offset(row * self.stride)] {
            words.extend([address.0 as u32, (address.0 >> 32) as u32]);
        }
    }

    fn changes_launches(&self, targets: &[(usize, usize)], before: u16) -> bool {
        targets.iter().any(|&(l, t)| self.users[l][t] == before)
    }

    fn insert(&mut self, data: Pointer, targets: Vec<(usize, usize)>) {
        for &(l, t) in &targets {
            self.users[l][t] += 1;
        }
        self.adapters.push(Some(Resident { data, targets }));
    }

    fn remove(&mut self, index: usize) {
        let adapter = self.adapters[index].take().unwrap();
        for (l, t) in adapter.targets {
            self.users[l][t] -= 1;
        }
    }
}

impl CudaBackend {
    fn discard_lora_graphs(&mut self) -> Result<()> {
        for (_, graph) in self.graphs.extract_if(|key, _| key.1) {
            self.gpu.destroy_graph(graph)?;
        }
        Ok(())
    }

    pub(super) fn upload_adapter(&mut self, adapter: &LoraAdapter) -> Result<()> {
        ensure!(
            self.lora.adapters.len() < u16::MAX as usize,
            "out of LoRA adapter numbers"
        );
        let packed = Packed::new(
            adapter,
            |m| self.module_shape(m),
            self.architecture.residual_scale,
        )?;
        self.gpu.attach()?;
        self.lora.users.resize(self.layers.len(), [0; 4]);
        let header = size_of_val(packed.parts.as_slice()) / 4;
        let data = self.gpu.alloc(header + packed.weights.len())?;
        // Publish the number only after a successful upload. On allocation failure the previous
        // adapters, including their scratch space, must still be usable.
        let upload = (|| -> Result<()> {
            self.gpu.write_now(data, &packed.parts)?;
            self.gpu.write_now(data.offset(header), &packed.weights)?;
            if packed.stride > self.lora.stride {
                let hidden = self.gpu.alloc(self.max_batch * packed.stride)?;
                if self.lora.hidden != Pointer::NULL
                    && let Err(err) = self.gpu.free(self.lora.hidden)
                {
                    self.gpu.free(hidden)?;
                    return Err(err);
                }
                self.lora.hidden = hidden;
                self.lora.stride = packed.stride;
            }
            if self.lora.changes_launches(&packed.targets, 0) {
                self.discard_lora_graphs()?;
            }
            Ok(())
        })();
        if let Err(err) = upload {
            self.gpu.free(data)?;
            return Err(err);
        }
        self.lora.insert(data, packed.targets);
        Ok(())
    }

    pub(super) fn unload_adapter(&mut self, number: u16) -> Result<()> {
        let Some(index) = number.checked_sub(1).map(usize::from) else {
            return Ok(());
        };
        let Some(Some(adapter)) = self.lora.adapters.get(index) else {
            return Ok(());
        };
        self.gpu.attach()?;
        let data = adapter.data;
        if self.lora.changes_launches(&adapter.targets, 1) {
            self.discard_lora_graphs()?;
        }
        self.gpu.free(data)?;
        self.lora.remove(index);
        if self.lora.users.iter().flatten().all(|&n| n == 0) {
            self.gpu.free(self.lora.hidden)?;
            self.lora.hidden = Pointer::NULL;
            self.lora.stride = 0;
        }
        Ok(())
    }

    /// Queue out += B (A input) for each row with an adapter.
    pub(super) fn lora(
        &self,
        layer: usize,
        target: usize,
        input: Pointer,
        batch: usize,
        out: Pointer,
        step: &StepPointers,
    ) -> Result<()> {
        if !step.any_adapter || self.lora.users[layer][target] == 0 {
            return Ok(());
        }
        let modules = TARGETS[target];
        let module = layer * Module::ALL.len() + modules[0] as usize;
        let in_dim = self.module_shape(modules[0]).0;
        let widths = modules.iter().map(|&m| self.module_shape(m).1);
        let widest = widths.clone().max().unwrap();
        let out_dim = widths.sum();
        // LORA_ROWS in kernels.cu. Two blocks of 8 warps cover rank 16 in one pass;
        // larger ranks use the same grid, so changing ranks doesn't change a graph.
        let blocks = batch.div_ceil(4);
        self.gpu.launch_grid(
            self.kernels.lora_shrink,
            [blocks, 2, modules.len()],
            256,
            0,
            &[
                Arg::Ptr(input),
                Arg::Int((self.precision == Precision::Bf16) as usize),
                Arg::Int(in_dim),
                Arg::Int(module),
                Arg::Ptr(step.adapters),
                Arg::Int(batch),
            ],
        )?;
        self.gpu.launch_grid(
            self.kernels.lora_expand,
            [blocks, widest.div_ceil(256), modules.len()],
            256,
            0,
            &[
                Arg::Int(in_dim),
                Arg::Int(out_dim),
                Arg::Int(module),
                Arg::Ptr(step.adapters),
                Arg::Int(batch),
                Arg::Ptr(out),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::LoraPair;

    #[test]
    fn packed_weights_skip_missing_projections_but_keep_their_output_offsets() {
        let mut adapter = LoraAdapter {
            name: "sparse".into(),
            layers: vec![Default::default(); 2],
        };
        let pair = |rank, a: &[f32], b: &[f32]| {
            Some(LoraPair {
                rank,
                a: a.to_vec(),
                b: b.to_vec(),
            })
        };
        adapter.layers[0][Module::Q as usize] = pair(2, &[1., 2., 3., 4.], &[5., 6., 7., 8.]);
        adapter.layers[0][Module::V as usize] = pair(1, &[9., 10.], &[11.]);
        adapter.layers[1][Module::Down as usize] = pair(1, &[12., 13.], &[14., 16.]);
        let shape = |m| {
            (
                2,
                if matches!(m, Module::K | Module::V) {
                    1
                } else {
                    2
                },
            )
        };
        let packed = Packed::new(&adapter, shape, 0.5).unwrap();
        assert_eq!(size_of::<Part>(), 24);
        let header = 2 * 7 * 6;
        let [q, k, v] = packed.parts[..3] else {
            unreachable!()
        };
        assert_eq!(
            (q.offset, q.rank, q.first_rank, q.first_out, q.width),
            (header, 2, 0, 0, 2)
        );
        assert_eq!((k.rank, k.width), (0, 0));
        assert_eq!(
            (v.offset, v.rank, v.first_rank, v.first_out, v.width),
            (header + 8, 1, 2, 3, 1)
        );
        let down = packed.parts[7 + Module::Down as usize];
        assert_eq!(
            (down.offset, down.first_rank, down.first_out),
            (header + 11, 0, 0)
        );
        assert_eq!(
            packed.weights,
            [
                1., 2., 3., 4., 5., 7., 6., 8., 9., 10., 11., 12., 13., 7., 8.
            ]
        );
        assert_eq!(packed.stride, 3);
        assert_eq!(packed.targets, [(0, 0), (1, 3)]);
        assert!(Packed::new(&adapter, |_| (3, 3), 1.).is_err());
    }

    #[test]
    fn changing_adapters_keeps_other_addresses_and_compatible_launches() {
        let mut lora = Lora {
            users: vec![[0; 4]; 2],
            hidden: Pointer(0x200000000),
            stride: 8,
            ..Default::default()
        };
        let qkv = vec![(0, 0), (1, 0)];
        let first = Pointer(0x100000010);
        assert!(lora.changes_launches(&qkv, 0));
        lora.insert(first, qkv.clone());
        assert!(!lora.changes_launches(&qkv, 0));
        lora.insert(Pointer(0x100000020), qkv.clone());
        assert!(!lora.changes_launches(&qkv, 1));
        lora.remove(0);
        assert!(lora.changes_launches(&[(0, 2)], 0));
        // A higher rank moves scratch. The reloaded adapter gets number 3 even if CUDA
        // reuses the first one's address. The next replay picks up both new addresses.
        lora.stride = 64;
        lora.hidden = Pointer(0x300000000);
        lora.insert(first, qkv.clone());
        let mut words = Vec::new();
        for (row, number) in [2, 0, 3].into_iter().enumerate() {
            lora.append_row(&mut words, number, row);
        }
        assert_eq!(words, [0x20, 1, 0, 3, 0, 0, 0, 0, 0x10, 1, 512, 3]);
        lora.remove(1);
        assert!(lora.changes_launches(&qkv, 1));
        lora.remove(2);
        assert_eq!(lora.users, [[0; 4]; 2]);
    }
}
