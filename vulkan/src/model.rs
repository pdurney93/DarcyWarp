// SPDX-License-Identifier: AGPL-3.0-only
//! Static topology. Numerical Galerkin sums, diagonal checks and solves run on the device.
use crate::{schedule::Schedule, sensitivity::Sensitivity, Result};
use std::io::Read;

// Read directly into aligned storage. Never allocate a second byte copy
// of a multi-step derivative history. On failure the caller drops the model.
pub(crate) fn append_f64(
    file: &mut std::fs::File,
    values: &mut Vec<f64>,
    count: usize,
) -> Result<()> {
    let start = values.len();
    values.resize(start + count, 0.);
    let tail = &mut values[start..];
    // SAFETY: a mutable f64 slice is initialized, contiguous with no
    // padding, and all possible byte sequences are valid f64 values.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(tail.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(tail))
    };
    file.read_exact(bytes)?;
    if cfg!(target_endian = "big") {
        for x in tail {
            *x = f64::from_bits(u64::from_le(x.to_bits()));
        }
    }
    Ok(())
}

pub type Params = [i32; 32];
pub struct Model {
    pub levels: Vec<Params>,
    pub planes: bool,
    pub indices: Vec<i32>,
    pub input: Vec<f64>,
    pub doubles: usize,
    pub z_size: usize,
    pub rows: Vec<usize>,
    pub cells: usize,
    pub restart: usize,
    pub schedule: Option<Schedule>,
    pub sensitivity: Option<Sensitivity>,
}

fn offset(size: &mut usize, count: usize) -> i32 {
    let start = *size;
    *size += count;
    start as i32
}

fn neighbour(i: usize, axis: usize, positive: bool, shape: [usize; 3]) -> Option<usize> {
    let stride = [1, shape[0], shape[0] * shape[1]][axis];
    let coord = (i / stride) % shape[axis];
    if positive {
        (coord + 1 < shape[axis]).then_some(i + stride)
    } else {
        (coord > 0).then_some(i.wrapping_sub(stride))
    }
}

fn coords(i: usize, shape: [usize; 3]) -> [usize; 3] {
    [
        i % shape[0],
        (i / shape[0]) % shape[1],
        i / (shape[0] * shape[1]),
    ]
}

impl Model {
    pub fn directed(&self) -> bool {
        self.schedule.as_ref().is_some_and(|s| s.directed)
    }

    pub fn load(path: &str, restart: usize, lines: bool) -> Result<Self> {
        let mut file = std::fs::File::open(path)?;
        let mut header = [0; 20];
        file.read_exact(&mut header)?;
        let wet_series = matches!(&header[..8], b"DWVK000A" | b"DWVK000B");
        let timeline = wet_series || matches!(&header[..8], b"DWVK0008" | b"DWVK0009");
        let derivatives = timeline || &header[..8] == b"DWVK0004";
        let directed = &header[..8] == b"DWVK0006";
        let routed = &header[..8] == b"DWVK0007";
        let convertible = wet_series || routed || directed || &header[..8] == b"DWVK0005";
        let periods = timeline || convertible || &header[..8] == b"DWVK0003";
        let scheduled = periods || &header[..8] == b"DWVK0002";
        if (!scheduled && !derivatives && &header[..8] != b"DWVK0001")
            || !(1..=64).contains(&restart)
        {
            return Err("invalid fixture or restart".into());
        }
        let mut shape = [0; 3];
        for (s, bytes) in shape.iter_mut().zip(header[8..].as_chunks::<4>().0) {
            *s = u32::from_le_bytes(*bytes) as usize;
        }
        if directed && shape[2] != 1 {
            return Err("directed drain schedule must be a single plane".into());
        }
        if lines && directed {
            return Err("directed schedules require the plane hierarchy".into());
        }
        if lines && scheduled && !periods {
            return Err("re-export scheduled lines with explicit period types".into());
        }
        if lines && shape[2] < 2 {
            return Err("vertical lines require a multilayer fixture".into());
        }
        let cells = shape
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or("size overflow")?;
        if cells == 0
            || cells > 16_000_000
            || (!scheduled && !derivatives && file.metadata()?.len() != 20 + 49 * cells as u64)
            || file.metadata()?.len() < 20 + 49 * cells as u64
        {
            return Err("invalid dimensions or payload size".into());
        }
        let mut state = vec![0u8; cells];
        file.read_exact(&mut state)?;
        // Equal free masks imply fixed offsets between all three
        // layers within either colour. Horizontal aggregation preserves
        // that invariant even when the two colours have different sizes.
        let planes = lines
            && shape[2] == 3
            && state.chunks_exact(cells / 3).skip(1).all(|plane| {
                plane
                    .iter()
                    .zip(&state)
                    .all(|(&a, &b)| (a == 1) == (b == 1))
            });
        let mut data = vec![0u8; cells * 8 * 6];
        file.read_exact(&mut data)?;
        let field = |plane: usize, i: usize| {
            let start = 8 * (plane * cells + i);
            f64::from_le_bytes(data[start..start + 8].try_into().unwrap())
        };
        let mut fixed = vec![0.];
        let mut slots = vec![-1; cells];
        let mut ids = Vec::new();
        for (i, &kind) in state.iter().enumerate() {
            if !field(0, i).is_finite() || field(0, i).abs() >= 1e20 || !field(1, i).is_finite() {
                return Err("invalid initial or source data".into());
            }
            match kind {
                0 => (),
                1 => ids.push(i),
                2 => {
                    slots[i] = -1 - fixed.len() as i32;
                    fixed.push(field(0, i));
                }
                _ => return Err("invalid cell state".into()),
            }
        }
        let n = ids.len();
        if n == 0 || (fixed.len() == 1 && !directed && !routed) {
            return Err("requires free rows and prescribed heads".into());
        }
        let mut indices = vec![0; 2 * n];
        let mut rows = Vec::new();
        let mut input = vec![0.; 3 * n + fixed.len()];
        input[n..n + fixed.len()].copy_from_slice(&fixed);
        let source = n + fixed.len();
        let scale = source + n;
        let mut doubles = input.len()
            + if directed {
                2 * (n + fixed.len() - 1)
            } else {
                6 * n
            };
        if lines && convertible {
            // Preserve C0 before the heads. Each trial replaces only the
            // four horizontal fine weights with the current conductances.
            doubles += 4 * n;
        }
        let h = offset(&mut doubles, n + fixed.len());
        let rhs = offset(&mut doubles, n);
        let delta = offset(&mut doubles, n);
        let work = offset(&mut doubles, n);
        let partials = offset(&mut doubles, n.div_ceil(256) * 9);
        let mut z_size = restart * n;
        let mut levels: Vec<Params> = Vec::new();
        let mut previous = Vec::new();
        loop {
            let fine = levels.is_empty();
            let count = ids.len();
            let mut order = Vec::with_capacity(count);
            let mut red = 0;
            for parity in 0..2 {
                for (dis, &id) in ids.iter().enumerate() {
                    let [x, y, z] = coords(id, shape);
                    if (x + y + if lines { 0 } else { z }) % 2 == parity {
                        let t = order.len();
                        order.push(id);
                        slots[id] = t as i32;
                        if fine {
                            indices[dis] = t as i32;
                            indices[n + t] = dis as i32;
                            input[t] = field(0, id);
                            input[source + t] = field(1, id);
                            input[scale + t] = field(2, id);
                            if !field(2, id).is_finite()
                                || field(2, id) < 0.
                                || (!directed && field(2, id) == 0.)
                            {
                                return Err("nonpositive principal diagonal".into());
                            }
                        }
                    }
                }
                if parity == 0 {
                    red = order.len();
                }
            }
            let adj = indices.len() as i32;
            for direction in 0..6 {
                let axis = direction % 3;
                for &id in &order {
                    let next = neighbour(id, axis, direction < 3, shape);
                    let link = next.map_or(-1, |j| slots[j]);
                    indices.push(link);
                    if fine {
                        let owner = if direction < 3 { Some(id) } else { next };
                        let c = owner.map_or(0., |j| field(3 + axis, j));
                        if !c.is_finite() || c < 0. || (link == -1 && c != 0.) {
                            return Err("invalid or masked face conductance".into());
                        }
                        input.push(c);
                    }
                }
            }
            if fine {
                // Follow only positive faces. A prescribed cell in a different
                // connected component is not a hydraulic restraint.
                let mut grounded = vec![false; count];
                let mut frontier = Vec::new();
                let base = scale + n;
                for t in 0..count {
                    let mut diagonal = 0.;
                    for k in [0, 3, 1, 4, 2, 5] {
                        let slot = k * count + t;
                        let c = input[base + slot];
                        diagonal += c;
                        if c > 0. && indices[adj as usize + slot] < -1 {
                            grounded[t] = true;
                        }
                    }
                    if !diagonal.is_finite()
                        || (!directed && diagonal == 0.)
                        || (diagonal - input[scale + t]).abs() > 8. * f64::EPSILON * diagonal
                    {
                        return Err("inconsistent principal diagonal".into());
                    }
                    if grounded[t] {
                        frontier.push(t);
                    }
                }
                while let Some(t) = frontier.pop() {
                    for k in 0..6 {
                        let slot = k * count + t;
                        let j = indices[adj as usize + slot];
                        if j >= 0 && !grounded[j as usize] && input[base + slot] > 0. {
                            grounded[j as usize] = true;
                            frontier.push(j as usize);
                        }
                    }
                }
                // A drain plane must prove current positive-conductance
                // connectivity to a physical anchor on device. Its ground
                // can switch with head, so C0 alone cannot certify the graph.
                if !directed && !routed && grounded.contains(&false) {
                    return Err("ungrounded free component".into());
                }
            }
            if directed {
                // Only +x and +y saturated conductances are required.
                // Keep +/- x,y indices, packed as x+,y+,x-,y-. Do this
                // after validating all six directions (including z=0).
                let begin = adj as usize;
                indices.copy_within(begin + 3 * count..begin + 5 * count, begin + 2 * count);
                indices.truncate(begin + 4 * count);
                if fine {
                    // Negative faces normally read their neighbour's +x/y
                    // slot. A prescribed owner has no free row. Give it two
                    // compact slots, addressed by the same signed link.
                    let mut prescribed = vec![0.; 2 * (fixed.len() - 1)];
                    if !prescribed.is_empty() {
                        for axis in 0..2 {
                            for i in 0..n {
                                let j = indices[begin + (2 + axis) * n + i];
                                if j < -1 {
                                    prescribed[2 * (-2 - j) as usize + axis] =
                                        input[scale + (4 + axis) * n + i];
                                }
                            }
                        }
                    }
                    input.truncate(scale + 3 * n);
                    input.extend_from_slice(&prescribed);
                    debug_assert_eq!(input.len(), h as usize);
                }
            }
            let weight = if fine && !directed {
                (scale + n) as i32
            } else {
                offset(&mut doubles, 6 * count)
            };
            // The fine directed diagonal is also the physical row scale.
            let diag = if fine && directed {
                scale as i32
            } else {
                offset(&mut doubles, count)
            };
            let inv = offset(&mut doubles, count);
            let anchor = offset(&mut doubles, count);
            // Anchor sums are dead once the Galerkin coefficients have
            // been built. Every cycle then replaces the complete RHS.
            let b = anchor;
            let x = if fine { 0 } else { offset(&mut z_size, count) };
            if let Some(prev) = levels.last_mut() {
                prev[9] = indices.len() as i32;
                for &(parent, _) in &previous {
                    indices.push(slots[parent]);
                }
                let kids = indices.len();
                indices.resize(kids + if lines || directed { 4 } else { 8 } * count, -1);
                for (child, &(parent, slot)) in previous.iter().enumerate() {
                    indices[kids + slot * count + slots[parent] as usize] = child as i32;
                }
                prev[10..16].copy_from_slice(&[kids as i32, count as i32, x, b, anchor, weight]);
            }
            // Vertical links already encode the successive free rows. A
            // negative upward link starts a segment, including after CHDs
            // or holes. Stable colour order partitions this compact list.
            let mut starts = 0;
            let mut red_lines = 0;
            let mut nlines = 0;
            if lines {
                starts = indices.len() as i32;
                for i in 0..count {
                    if indices[adj as usize + 5 * count + i] < 0 {
                        indices.push(i as i32);
                        nlines += 1;
                        red_lines += i32::from(i < red);
                    }
                }
            }
            levels.push([
                count as i32,
                red as i32,
                adj,
                weight,
                diag,
                inv,
                anchor,
                b,
                x,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                n as i32,
                h,
                0,
                source as i32,
                scale as i32,
                rhs,
                delta,
                work,
                partials,
                0,
                starts,
                red_lines,
                restart as i32,
                nlines,
                0,
            ]);
            if fine {
                rows = indices[..n].iter().map(|&i| i as usize).collect();
            }
            if count < 128
                || levels.len() == if directed { 8 } else { 9 }
                || (lines && shape[..2] == [1, 1])
            {
                break;
            }
            let mut coarse = shape.map(|v| v.div_ceil(2));
            if lines {
                coarse[2] = shape[2];
            }
            let total = coarse.iter().product();
            slots = vec![-1; total];
            previous.clear();
            for &id in &order {
                let [x, y, z] = coords(id, shape);
                let layer = if lines { z } else { z / 2 };
                let parent = x / 2 + coarse[0] * (y / 2 + coarse[1] * layer);
                let slot = (x & 1) + 2 * (y & 1) + if lines { 0 } else { 4 * (z & 1) };
                previous.push((parent, slot));
                slots[parent] = 0;
            }
            ids = (0..total).filter(|&i| slots[i] >= 0).collect();
            shape = coarse;
        }
        if lines && convertible {
            let base = scale + n;
            input.extend_from_within(base..base + 2 * n);
            input.extend_from_within(base + 3 * n..base + 5 * n);
            debug_assert_eq!(input.len(), h as usize);
        }
        let sensitivity = if derivatives {
            Some(Sensitivity::read(
                &mut file,
                levels[0],
                &mut doubles,
                &indices,
                &input,
                header[7],
            )?)
        } else {
            None
        };
        let schedule = if scheduled {
            Some(Schedule::read(
                &mut file,
                &mut levels[0],
                &mut doubles,
                &input[scale..scale + n],
                fixed.len() - 1,
                header[7],
            )?)
        } else {
            None
        };
        if routed {
            crate::streams::bind(schedule.as_ref().unwrap(), &levels[0], &mut indices, &input)?;
        }
        if directed {
            let s = schedule.as_ref().unwrap();
            let start = s.steps[0].source as usize - s.upload;
            let offsets = s.steps[0].offsets as usize - s.upload;
            let mut inflow = false;
            for (r, &t) in indices[..n].iter().enumerate() {
                let level = input[t as usize];
                let bottom = s.forcing[n + r];
                if level <= bottom || s.forcing[2 * n + s.fixed + r] <= 0. {
                    return Err("directed drain start must be wet and convertible".into());
                }
                let entries = &s.forcing[offsets..=offsets + n];
                for k in entries[r] as usize..entries[r + 1] as usize {
                    let pos = offsets + n + 1 + 4 * k;
                    if s.forcing[pos + 3] != 0. || s.forcing[pos + 1] != level {
                        return Err("expected a drain at the initial head".into());
                    }
                    inflow |= s.forcing[pos] > 0. && s.forcing[start + r] > 0.;
                }
            }
            if !inflow {
                return Err("missing positive source on drain switch".into());
            }
        }
        if let (Some(data), Some(plan)) = (&sensitivity, &schedule) {
            if (data.shared_k && data.pairs != plan.steps.len())
                || !data.pairs.is_multiple_of(plan.steps.len())
            {
                return Err(
                    "expected one derivative input per scheduled endpoint and direction set".into(),
                );
            }
        }
        Ok(Self {
            sensitivity,
            schedule,
            levels,
            planes,
            indices,
            input,
            doubles,
            z_size,
            rows,
            cells,
            restart,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_map_and_component_checks() -> Result<()> {
        // Four cells in a row. The first is fixed. Removing the central
        // face leaves a positive diagonal but no datum on the far pair.
        let path = std::env::temp_dir().join(format!("dw-fixture-{}.bin", std::process::id()));
        let path = path.to_str().unwrap();
        for connected in [true, false] {
            let mut payload = b"DWVK0001".to_vec();
            for n in [4u32, 1, 1] {
                payload.extend(n.to_le_bytes());
            }
            payload.extend([2, 1, 1, 1]);
            let mid = f64::from(connected);
            for plane in [
                [1.; 4],
                [0.; 4],
                [1., 1. + mid, 1. + mid, 1.],
                [1., mid, 1., 0.],
                [0.; 4],
                [0.; 4],
            ] {
                for x in plane {
                    payload.extend(x.to_le_bytes());
                }
            }
            std::fs::write(path, payload)?;
            let result = Model::load(path, 24, false);
            if connected {
                let m = result?;
                assert_eq!(m.rows, [1, 0, 2]);
                assert_eq!(m.levels[0][1], 1);
                assert_eq!(&m.indices[6..9], &[2, 0, -1]);
            } else {
                assert_eq!(
                    result.err().unwrap().to_string(),
                    "ungrounded free component"
                );
            }
        }
        std::fs::remove_file(path)?;
        Ok(())
    }
}
