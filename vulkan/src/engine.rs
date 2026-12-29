// SPDX-License-Identifier: AGPL-3.0-only
//! One descriptor set and one primary command per reusable decision interval.
use crate::{
    context::{Context, Timing},
    model::{Model, Params},
    Result,
};
use ash::vk::{self, PipelineStageFlags as Stage};
use std::{collections::HashMap, io::Cursor, time::Instant};

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
const CHUNK: usize = 8 << 20;
pub const REPORT: usize = 20;
const COMPUTE: Stage = Stage::COMPUTE_SHADER;

pub struct Engine {
    pub c: Context,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    buffers: Vec<vk::Buffer>,
    staging: vk::Buffer,
    pipelines: HashMap<&'static str, vk::Pipeline>,
    pub mode: String,
    pub pipeline_s: f64,
    pub batch: usize,
    sizes: Vec<u32>,
}
pub struct Commands<'a> {
    e: &'a Engine,
    pub cmd: vk::CommandBuffer,
    count: u32,
    pub indirect: bool,
    labels: Vec<&'static str>,
}
pub struct Replay {
    cmd: vk::CommandBuffer,
    pub count: u32,
    pub labels: Vec<&'static str>,
    pub download: bool,
}

fn bytes<T>(data: &[T]) -> &[u8] {
    // Only used with plain integer and IEEE arrays, never struct padding.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}
impl Engine {
    pub unsafe fn new(model: &Model, mode: &str, pci: &str) -> Result<Self> {
        if !cfg!(target_endian = "little") {
            return Err("little endian host required".into());
        }
        let mut c = Context::open(pci)?;
        let batch = std::env::var("DW_VK_BATCH")
            .unwrap_or_else(|_| "1".into())
            .parse::<usize>()?;
        if !(1..=model.restart).contains(&batch) {
            return Err("invalid column batch".into());
        }
        let mut groups = vec![1];
        for p in &model.levels {
            for count in [p[0], p[1], p[0] - p[1]] {
                let width = (count as u32).div_ceil(256);
                if width != 0 && !groups.contains(&width) {
                    groups.push(width);
                }
            }
        }
        let mut table = Vec::new();
        for width in groups {
            table.extend([width, 1, 1]);
        }

        let mode = match mode {
            "auto" if c.shuffle32 => "shuffle",
            "auto" | "shared" => "shared",
            "shuffle" if c.shuffle32 => "shuffle",
            _ => return Err("unsupported reduction mode".into()),
        };
        if model.rows.len().div_ceil(256) > c.limit as usize {
            return Err("dispatch exceeds limit".into());
        }
        let sizes = [
            8 * model.doubles,
            4 * model.indices.len(),
            8 * model.rows.len() * (model.restart + 1),
            8 * model.z_size,
            8 * 4608,
            4096,
        ];
        let mut buffers = Vec::new();
        for &size in &sizes {
            buffers.push(c.allocate(size as u64, false)?);
        }
        let staging = c.allocate(CHUNK as u64, true)?;
        let start = Instant::now();
        let d = &c.device;
        let mut bindings = Vec::new();
        for i in 0..sizes.len() {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            );
        }
        let set_layout = d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )?;
        c.set_layouts.push(set_layout);
        let layout = d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&[set_layout])
                .push_constant_ranges(&[vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    .size(128)]),
            None,
        )?;
        c.layouts.push(layout);
        let set = d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(c.descriptors)
                .set_layouts(&[set_layout]),
        )?[0];
        for (i, &buffer) in buffers.iter().enumerate() {
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .range(sizes[i] as u64)];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info)],
                &[],
            );
        }
        let mut pipelines = HashMap::new();
        for &(id, blob) in SHADERS {
            let name = if let Some(name) = id.strip_suffix(mode) {
                name
            } else if id.ends_with("shuffle") || id.ends_with("shared") {
                continue;
            } else {
                id
            };
            let code = ash::util::read_spv(&mut Cursor::new(blob))?;
            let module =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let result = d.create_compute_pipelines(
                c.cache,
                &[vk::ComputePipelineCreateInfo::default()
                    .layout(layout)
                    .stage(stage)],
                None,
            );
            d.destroy_shader_module(module, None);
            let pipeline = result.map_err(|(_, err)| err)?[0];
            c.pipelines.push(pipeline);
            pipelines.insert(name, pipeline);
        }
        let pipeline_s = start.elapsed().as_secs_f64();
        let e = Self {
            c,
            set,
            layout,
            buffers,
            staging,
            pipelines,
            mode: mode.into(),
            pipeline_s,
            batch,
            sizes: table,
        };
        e.upload(0, bytes(&model.input))?;
        e.upload(1, bytes(&model.indices))?;
        Ok(e)
    }

    unsafe fn upload(&self, slot: usize, data: &[u8]) -> Result<()> {
        let c = &self.c;
        for (i, chunk) in data.chunks(CHUNK).enumerate() {
            let ptr = c.map(self.staging)?;
            std::ptr::copy_nonoverlapping(chunk.as_ptr(), ptr, chunk.len());
            c.unmap(self.staging);
            c.begin(c.transfer)?;
            c.device.cmd_copy_buffer(
                c.transfer,
                self.staging,
                self.buffers[slot],
                &[vk::BufferCopy::default()
                    .dst_offset((i * CHUNK) as u64)
                    .size(chunk.len() as u64)],
            );
            c.barrier(c.transfer, Stage::TRANSFER, COMPUTE | Stage::TRANSFER);
            c.end(c.transfer)?;
            c.submit(c.transfer)?;
        }
        Ok(())
    }
    pub unsafe fn read(&self, offset: usize, count: usize) -> Result<Vec<f64>> {
        let c = &self.c;
        let mut output = vec![0.; count];
        for (i, chunk) in output.chunks_mut(CHUNK / 8).enumerate() {
            let size = std::mem::size_of_val(chunk);
            c.begin(c.transfer)?;
            c.barrier(c.transfer, COMPUTE | Stage::TRANSFER, Stage::TRANSFER);
            c.device.cmd_copy_buffer(
                c.transfer,
                self.buffers[0],
                self.staging,
                &[vk::BufferCopy::default()
                    .src_offset((offset * 8 + i * CHUNK) as u64)
                    .size(size as u64)],
            );
            c.barrier(c.transfer, Stage::TRANSFER, Stage::HOST);
            c.end(c.transfer)?;
            c.submit(c.transfer)?;
            let ptr = c.map(self.staging)?;
            std::ptr::copy_nonoverlapping(ptr, chunk.as_mut_ptr().cast(), size);
            c.unmap(self.staging);
        }
        Ok(output)
    }
    pub unsafe fn record(&self) -> Result<Commands<'_>> {
        let c = &self.c;
        let cmd = c.command()?;
        c.begin(cmd)?;
        c.device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.layout,
            0,
            &[self.set],
            &[],
        );
        Ok(Commands {
            e: self,
            cmd,
            count: 0,
            indirect: false,
            labels: Vec::new(),
        })
    }
    pub unsafe fn run(&self, replay: &Replay, out: &mut [f64; REPORT]) -> Result<Timing> {
        let t = self.c.submit(replay.cmd)?;
        if replay.download {
            let ptr = self.c.map(self.staging)?;
            std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr().cast(), REPORT * 8);
            self.c.unmap(self.staging);
            if out[0] != 0.0 {
                return Err(format!("solver guard {out:?}").into());
            }
        }
        Ok(t)
    }
}
impl Commands<'_> {
    pub unsafe fn restore(&self, p: Params) {
        let c = &self.e.c;
        c.barrier(self.cmd, COMPUTE | Stage::TRANSFER, Stage::TRANSFER);
        for &b in &self.e.buffers[4..] {
            c.device.cmd_fill_buffer(self.cmd, b, 0, vk::WHOLE_SIZE, 0);
        }
        c.device.cmd_copy_buffer(
            self.cmd,
            self.e.buffers[0],
            self.e.buffers[0],
            &[vk::BufferCopy::default()
                .dst_offset(8 * p[18] as u64)
                .size(8 * p[20] as u64)],
        );
        c.barrier(self.cmd, Stage::TRANSFER, COMPUTE);
    }
    pub unsafe fn begin_batch(&self) {
        let c = &self.e.c;
        c.barrier(
            self.cmd,
            Stage::DRAW_INDIRECT | COMPUTE | Stage::TRANSFER,
            Stage::TRANSFER,
        );
        c.device
            .cmd_update_buffer(self.cmd, self.e.buffers[5], 16, bytes(&self.e.sizes));
        c.barrier(self.cmd, Stage::TRANSFER, Stage::DRAW_INDIRECT | COMPUTE);
    }
    pub unsafe fn launch(&mut self, name: &'static str, mut p: Params, threads: i32) {
        if threads <= 0 {
            return;
        }
        let c = &self.e.c;
        let groups = if matches!(name, "rotate" | "backsolve") {
            1
        } else {
            (threads as u32).div_ceil(256)
        };
        c.device.cmd_bind_pipeline(
            self.cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.e.pipelines[name],
        );
        let gate = name == "rotate" && self.e.batch > 1;
        if gate {
            p[31] = self.e.sizes.len() as i32;
            // No previous indirect read may race with the rotation disabling a batch.
            c.barrier(self.cmd, Stage::DRAW_INDIRECT, COMPUTE);
        }
        c.device.cmd_push_constants(
            self.cmd,
            self.e.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytes(&p),
        );
        if self.indirect {
            let i = self
                .e
                .sizes
                .chunks(3)
                .position(|row| row[0] == groups)
                .unwrap();
            c.device
                .cmd_dispatch_indirect(self.cmd, self.e.buffers[5], 16 + 12 * i as u64);
        } else {
            c.device.cmd_dispatch(self.cmd, groups, 1, 1);
        }
        c.barrier(
            self.cmd,
            COMPUTE,
            if gate {
                COMPUTE | Stage::DRAW_INDIRECT
            } else {
                COMPUTE
            },
        );
        if c.profile {
            assert!(self.count < 16384);
            let query = 2 + self.count;
            c.device.cmd_reset_query_pool(self.cmd, c.queries, query, 1);
            c.device
                .cmd_write_timestamp(self.cmd, Stage::COMPUTE_SHADER, c.queries, query);
            self.labels.push(name);
        }
        self.count += 1;
    }
    pub unsafe fn finish(self, download: bool) -> Result<Replay> {
        let c = &self.e.c;
        if download {
            c.barrier(self.cmd, COMPUTE, Stage::TRANSFER);
            c.device.cmd_copy_buffer(
                self.cmd,
                self.e.buffers[4],
                self.e.staging,
                &[vk::BufferCopy::default().size((8 * REPORT) as u64)],
            );
            c.barrier(self.cmd, Stage::TRANSFER, Stage::HOST | COMPUTE);
        }
        c.end(self.cmd)?;
        Ok(Replay {
            cmd: self.cmd,
            count: self.count,
            labels: self.labels,
            download,
        })
    }
}
