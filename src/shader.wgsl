// gpu-lexer's network, rewritten to do the same arithmetic with less work: four channels at a time,
// matrix products tiled so that several parts share each weight, and only parts that are not
// whitespace in the classifier. scripts/shader.js adds the constants in capitals and `Half`, four
// 16-bit floats with `load` and `store`.

// Blocks before `first_block` are done. `first_part` is that block's first part.
struct Params { streams: u32, first_block: u32, end_block: u32, first_part: u32, }
struct Stream { part: u32, parts: u32, block: u32, blocks: u32, node: u32, leaves: u32, }
// `styled` has a bit for each part that is not whitespace. `before` and `after` are the nearest such
// parts outside the block, or NONE.
struct Block { part: u32, parts: u32, stream: u32, index: u32, styled: u32, before: u32, after: u32, pad: u32, }

@group(0) @binding(0) var<storage, read> features: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> labels: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> streams: array<Stream>;
@group(0) @binding(4) var<storage, read> blocks: array<Block>;
// Whole numbers; the products are scaled afterwards, which keeps the weights exact in 16 bits.
@group(0) @binding(5) var<storage, read> matrices: array<array<Half, 4>, MATRICES>;
@group(0) @binding(6) var<storage, read> vectors: array<vec4f, VECTORS>;
// Each part's local state before its tanh, then its leaf in the tree.
@group(0) @binding(7) var<storage, read_write> leaves: array<Half>;
@group(0) @binding(8) var<storage, read_write> up: array<Half>;
// First each block's transfer function and incoming states, later the tree's way down.
@group(0) @binding(9) var<storage, read_write> scratch: array<vec4f>;
// The tree's context for each part from `first_part` on.
@group(0) @binding(10) var<storage, read_write> contexts: array<Half>;

const NONE = 0xffffffffu;

// A block has 32 parts of 32 channels, held as 8 vectors of four.
var<workgroup> raw: array<Half, 304>;
var<workgroup> states: array<vec4f, 256>;
var<workgroup> gates: array<Half, 256>;
var<workgroup> targets: array<Half, 256>;
var<workgroup> tree: array<Half, 512>;

fn group_index(id: vec3u) -> u32 { return id.x + id.y * 65535u; }
fn sigmoid(v: vec4f) -> vec4f { return 1.0 / (1.0 + exp(-v)); }
fn matrix(i: u32) -> mat4x4f {
  let tile = matrices[i];
  return mat4x4f(load(tile[0]), load(tile[1]), load(tile[2]), load(tile[3]));
}
fn row(i: u32, q: u32) -> vec4f { return load(matrices[EMBEDDING + i * 2u + q / 4u][q & 3u]); }

// The sum of a part's feature embeddings, a whole number.
fn embed(part: u32, q: u32) -> vec4f {
  let a = features[part].x;
  let b = features[part].y;
  var sum = row(a & 3u, q) + row(4u + (((a >> 2u) & 7u)), q) + row(12u + (((a >> 5u) & 127u)), q) + row(140u + (((a >> 12u) & 127u)), q);
  if ((a & 3u) == 0u) { sum += row(268u + (((a >> 19u) & 255u)), q) + row(524u + (((b >> 15u) & 127u)), q); }
  for (var flags = b & 127u; flags != 0u; flags &= flags - 1u) { sum += row(652u + firstTrailingBit(flags), q); }
  // Zero means "none" in each of these.
  let previous = ((b >> 7u) & 15u);
  let next = ((b >> 11u) & 15u);
  let previous_symbols = ((b >> 22u) & 31u);
  let next_symbols = b >> 27u;
  if (previous != 0u) { sum += row(658u + previous, q); }
  if (next != 0u) { sum += row(672u + next, q); }
  if (previous_symbols != 0u) { sum += row(686u + previous_symbols, q); }
  if (next_symbols != 0u) { sum += row(717u + next_symbols, q); }
  return sum;
}

// Slots 0 to 31 of `raw` are the block's parts, 32 and 33 the two before it, 34 and 35 the two after
// it, and 36 and 37 its `before` and `after`.
fn slot_part(slot: u32, block: Block) -> u32 {
  let stream = streams[block.stream];
  if (slot < 32u) { return select(NONE, block.part + slot, slot < block.parts); }
  if (slot < 34u) { return select(NONE, block.part + slot - 34u, block.part + slot >= stream.part + 34u); }
  if (slot < 36u) {
    let part = block.part + block.parts + slot - 34u;
    return select(NONE, part, part < stream.part + stream.parts);
  }
  return select(block.after, block.before, slot == 36u);
}

// Each part's local state: its features, those of its neighbors, and of the nearest parts with text.
@compute @workgroup_size(128)
fn localize(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let index = group_index(id);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  for (var at = lane; at < 304u; at += 128u) {
    // Slots without a part stay zero, as workgroup memory starts out.
    let part = slot_part(at >> 3u, block);
    if (part != NONE) { raw[at] = store(embed(part, at & 7u)); }
  }
  workgroupBarrier();
  for (var at = lane; at < block.parts * 8u; at += 128u) {
    let part = at >> 3u;
    let q = at & 7u;
    var sum = vec4f();
    for (var tap = 0u; tap < 5u; tap++) {
      var slot = part + tap - 2u;
      if (part + tap < 2u) { slot = 32u + part + tap; } else if (slot >= block.parts) { slot += 34u - block.parts; }
      sum += load(raw[slot * 8u + q]) * vectors[TAPS + tap * 8u + q];
    }
    let before = block.styled & ((1u << part) - 1u);
    let after = block.styled & ~((2u << part) - 1u);
    let previous = select(firstLeadingBit(before), 36u, before == 0u);
    let next = select(firstTrailingBit(after), 37u, after == 0u);
    sum += load(raw[previous * 8u + q]) * vectors[NEAREST + q] + load(raw[next * 8u + q]) * vectors[NEAREST + 8u + q];
    leaves[block.part * 8u + at] = store(sum * EMBEDDING_SCALE + vectors[LEAF_BIAS + q]);
  }
}

// Reads the local states, and leaves in `gates` and `targets` how each part moves a running state s:
// s += gate * (target - s). Storing the gate rather than 1 - gate keeps 16 bits enough.
fn read_block(block: Block, lane: u32) {
  for (var at = lane; at < block.parts * 8u; at += 128u) { states[at] = tanh(load(leaves[block.part * 8u + at])); }
  workgroupBarrier();
  // Each thread moves two parts by four channels.
  let a = lane / 8u * 16u;
  let b = a + 8u;
  let q = lane & 7u;
  if (a < block.parts * 8u) {
    var input_a = vec4f();
    var input_b = vec4f();
    var gate_a = vec4f();
    var gate_b = vec4f();
    for (var c = 0u; c < 8u; c++) {
      let input = matrix(INPUT + q * 8u + c);
      let gate = matrix(GATE + q * 8u + c);
      input_a += input * states[a + c];
      input_b += input * states[b + c];
      gate_a += gate * states[a + c];
      gate_b += gate * states[b + c];
    }
    let input_bias = vectors[INPUT_BIAS + q];
    let gate_bias = vectors[GATE_BIAS + q];
    targets[a + q] = store(tanh(input_a * INPUT_SCALE + input_bias));
    targets[b + q] = store(tanh(input_b * INPUT_SCALE + input_bias));
    gates[a + q] = store(sigmoid(-gate_a * GATE_SCALE - gate_bias));
    gates[b + q] = store(sigmoid(-gate_b * GATE_SCALE - gate_bias));
  }
  workgroupBarrier();
}

// Each block as one affine step in either direction: state * keep + forward, or + backward.
@compute @workgroup_size(128)
fn summarize(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let index = group_index(id);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  read_block(block, lane);
  if (lane >= 16u) { return; }
  let q = lane & 7u;
  let backward = lane >= 8u;
  var keep = vec4f(1.0);
  var state = vec4f();
  for (var step = 0u; step < block.parts; step++) {
    let at = select(step, block.parts - 1u - step, backward) * 8u + q;
    let gate = load(gates[at]);
    keep -= keep * gate;
    state += gate * (load(targets[at]) - state);
  }
  let out = (index * 8u + q) * 4u;
  if (backward) { scratch[out + 2u] = state; } else { scratch[out] = keep; scratch[out + 1u] = state; }
}

var<workgroup> keeps: array<vec4f, 256>;
var<workgroup> sums: array<vec4f, 256>;

// Replaces each block's step with the state that reaches the block. One workgroup for each direction
// of a stream scans 32 blocks at a time.
@compute @workgroup_size(256)
fn carry(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let index = group_index(id);
  if (index >= params.streams * 2u) { return; }
  let stream = streams[index / 2u];
  let backward = index & 1u;
  let q = lane & 7u;
  let row = lane >> 3u;
  var carried = vec4f();
  for (var first = 0u; first < stream.blocks; first += 32u) {
    let block = first + row;
    let inside = block < stream.blocks;
    let at = ((stream.block + select(block, stream.blocks - 1u - block, backward == 1u)) * 8u + q) * 4u;
    var keep = vec4f(1.0);
    var sum = vec4f();
    if (inside) { keep = scratch[at]; sum = scratch[at + 1u + backward]; }
    keeps[lane] = keep;
    sums[lane] = sum;
    for (var step = 1u; step < 32u; step *= 2u) {
      workgroupBarrier();
      var left_keep = vec4f(1.0);
      var left_sum = vec4f();
      if (row >= step) { left_keep = keeps[lane - step * 8u]; left_sum = sums[lane - step * 8u]; }
      workgroupBarrier();
      sum += keep * left_sum;
      keep *= left_keep;
      keeps[lane] = keep;
      sums[lane] = sum;
    }
    workgroupBarrier();
    if (inside) {
      var state = carried;
      if (row > 0u) { state = keeps[lane - 8u] * carried + sums[lane - 8u]; }
      scratch[at + 1u + backward] = state;
    }
    carried = keeps[248u + q] * carried + sums[248u + q];
    workgroupBarrier();
  }
}

// Channel c mixes with channel c ^ 2^depth: within a vector for the first two levels, else with another vector.
fn swap(v: vec4f, depth: u32) -> vec4f { return select(v.zwxy, v.yxwz, depth == 0u); }
fn partner(q: u32, depth: u32) -> u32 { return select(q, q ^ ((1u << min(depth, 4u)) >> 2u), depth > 1u); }

fn merged(left: vec4f, right: vec4f, left_cross: vec4f, right_cross: vec4f, q: u32, depth: u32) -> vec4f {
  let at = min(depth, 11u) * 8u + q;
  let mixed = tanh(left * vectors[MERGE + at] + right * vectors[MERGE + 96u + at] + left_cross * vectors[MERGE + 192u + at] +
    right_cross * vectors[MERGE + 288u + at] + vectors[MERGE + 384u + at]);
  return (mixed + select(right, left, q < 4u)) * 0.5;
}
fn descended(parent: vec4f, own: vec4f, sibling: vec4f, parent_cross: vec4f, own_cross: vec4f, sibling_cross: vec4f,
  q: u32, depth: u32, side: u32) -> vec4f {
  let at = min(depth, 11u) * 8u + q;
  let mixed = tanh(parent * vectors[DOWN + at] + own * vectors[DOWN + 96u + at] + sibling * vectors[DOWN + 192u + at] +
    parent_cross * vectors[DOWN + 288u + at] + own_cross * vectors[DOWN + 384u + at] + sibling_cross * vectors[DOWN + 480u + at] +
    vectors[DOWN + 576u + side * 96u + at]);
  return mix(mixed, parent, vectors[DOWN + 768u + at]);
}
fn crossed(node: u32, q: u32, depth: u32) -> vec4f {
  let v = load(tree[node * 8u + partner(q, depth)]);
  if (depth < 2u) { return swap(v, depth); }
  return v;
}

// Fills nodes 0 to 30 of the block's tree from the 32 leaves behind them.
fn climb(parts: u32, lane: u32) {
  var nodes = 16u;
  var valid = parts;
  for (var depth = 0u; depth < 5u; depth++) {
    for (var at = lane; at < nodes * 8u; at += 128u) {
      let left = (at >> 3u) * 2u;
      let child = nodes * 2u - 1u + left;
      let q = at & 7u;
      var v = vec4f();
      if (left < valid) {
        v = load(tree[child * 8u + q]);
        if (left + 1u < valid) {
          v = merged(v, load(tree[child * 8u + 8u + q]), crossed(child, q, depth), crossed(child + 1u, q, depth), q, depth);
        }
      }
      tree[(nodes - 1u) * 8u + at] = store(v);
    }
    workgroupBarrier();
    nodes /= 2u;
    valid = (valid + 1u) / 2u;
  }
}

// Runs the states through each block and mixes them into its leaves.
@compute @workgroup_size(128)
fn contextualize(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let index = group_index(id);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  read_block(block, lane);
  let q = lane & 7u;
  // `tree` first holds the states, 8 vectors forward and 8 backward for each part.
  if (lane < 16u) {
    let backward = lane >> 3u;
    var state = scratch[(index * 8u + q) * 4u + 1u + backward];
    for (var step = 0u; step < block.parts; step++) {
      let part = select(step, block.parts - 1u - step, backward == 1u);
      state += load(gates[part * 8u + q]) * (load(targets[part * 8u + q]) - state);
      tree[part * 16u + lane] = store(state);
    }
  }
  workgroupBarrier();
  let part = lane / 8u * 2u;
  if (part < block.parts) {
    var a = vec4f();
    var b = vec4f();
    for (var c = 0u; c < 16u; c++) {
      let weights = matrix(MIX + q * 16u + c);
      a += weights * load(tree[part * 16u + c]);
      b += weights * load(tree[part * 16u + 16u + c]);
    }
    let at = part * 8u + q;
    let bias = vectors[MIX_BIAS + q];
    a = tanh(a * MIX_SCALE + states[at] + bias);
    b = tanh(b * MIX_SCALE + states[at + 8u] + bias);
    leaves[block.part * 8u + at] = store(a);
    if (part + 1u < block.parts) { leaves[block.part * 8u + at + 8u] = store(b); }
  }
}

// Leaves the block's tree in `tree`, from the root down.
fn plant(block: Block, lane: u32) {
  for (var at = lane; at < block.parts * 8u; at += 128u) { tree[248u + at] = leaves[block.part * 8u + at]; }
  workgroupBarrier();
  climb(block.parts, lane);
}

@compute @workgroup_size(128)
fn root(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let index = group_index(id);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  let stream = streams[block.stream];
  plant(block, lane);
  if (lane < 8u) { up[(stream.node + stream.leaves - 1u + block.index) * 8u + lane] = tree[lane]; }
}

fn up_crossed(node: u32, q: u32, depth: u32) -> vec4f {
  let v = load(up[node * 8u + partner(q, depth)]);
  if (depth < 2u) { return swap(v, depth); }
  return v;
}

// Climbs from the roots of a stream's blocks to the root of the stream, and descends again.
@compute @workgroup_size(256)
fn span_stream(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let index = group_index(id);
  if (index >= params.streams) { return; }
  let stream = streams[index];
  let q = lane & 7u;
  var valid = stream.blocks;
  var depth = 5u;
  for (var nodes = stream.leaves / 2u; nodes > 0u; nodes /= 2u) {
    for (var left = (lane >> 3u) * 2u; left < valid; left += 64u) {
      let child = stream.node + nodes * 2u - 1u + left;
      var v = load(up[child * 8u + q]);
      if (left + 1u < valid) {
        v = merged(v, load(up[child * 8u + 8u + q]), up_crossed(child, q, depth), up_crossed(child + 1u, q, depth), q, depth);
      }
      up[(stream.node + nodes - 1u + left / 2u) * 8u + q] = store(v);
    }
    storageBarrier();
    workgroupBarrier();
    valid = (valid + 1u) / 2u;
    depth++;
  }
  if (lane < 8u) { scratch[stream.node * 8u + q] = load(up[stream.node * 8u + q]); }
  storageBarrier();
  workgroupBarrier();
  for (var nodes = 1u; nodes < stream.leaves; nodes *= 2u) {
    depth--;
    let below = stream.leaves / (nodes * 2u);
    valid = (stream.blocks + below - 1u) / below;
    for (var left = (lane >> 3u) * 2u; left < valid; left += 64u) {
      let node = stream.node + nodes - 1u + left / 2u;
      let child = stream.node + nodes * 2u - 1u + left;
      let parent = scratch[node * 8u + q];
      if (left + 1u >= valid) { scratch[child * 8u + q] = parent; continue; }
      let a = load(up[child * 8u + q]);
      let b = load(up[child * 8u + 8u + q]);
      let a_cross = up_crossed(child, q, depth);
      let b_cross = up_crossed(child + 1u, q, depth);
      let parent_cross = scratch[node * 8u + partner(q, depth)];
      scratch[child * 8u + q] = descended(parent, a, b, parent_cross, a_cross, b_cross, q, depth, 0u);
      scratch[child * 8u + 8u + q] = descended(parent, b, a, parent_cross, b_cross, a_cross, q, depth, 1u);
    }
    storageBarrier();
    workgroupBarrier();
  }
}

var<workgroup> next: array<Half, 256>;

// Descends from each block's root to the context of each of its parts.
@compute @workgroup_size(128)
fn descend(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let index = params.first_block + group_index(id);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  let stream = streams[block.stream];
  plant(block, lane);
  if (lane < 8u) { tree[lane] = store(scratch[(stream.node + stream.leaves - 1u + block.index) * 8u + lane]); }
  workgroupBarrier();
  // Each level replaces the nodes it was computed from, by way of `next`.
  var depth = 4u;
  for (var nodes = 2u; nodes <= 32u; nodes *= 2u) {
    let below = 32u / nodes;
    let valid = (block.parts + below - 1u) / below;
    for (var at = lane; at < valid * 8u; at += 128u) {
      let node = at >> 3u;
      let q = at & 7u;
      let parent = nodes / 2u - 1u + node / 2u;
      let own = nodes - 1u + node;
      let sibling = nodes - 1u + (node ^ 1u);
      var v = load(tree[parent * 8u + q]);
      if ((node | 1u) < valid) {
        v = descended(v, load(tree[own * 8u + q]), load(tree[sibling * 8u + q]), crossed(parent, q, depth),
          crossed(own, q, depth), crossed(sibling, q, depth), q, depth, node & 1u);
      }
      next[at] = store(v);
    }
    workgroupBarrier();
    for (var at = lane; at < valid * 8u; at += 128u) { tree[(nodes - 1u) * 8u + at] = next[at]; }
    workgroupBarrier();
    depth--;
  }
  for (var at = lane; at < block.parts * 8u; at += 128u) { contexts[(block.part - params.first_part) * 8u + at] = tree[248u + at]; }
}

// The classifier takes 16 styled parts at a time: 64 leaf and context channels and 16 predicted
// lexical states in, 176 hidden units, 9 scores out.
var<workgroup> inputs: array<Half, 320>;
var<workgroup> chosen: array<u32, 16>;
var<workgroup> hidden: array<Half, 704>;
var<workgroup> scores: array<vec4f, 48>;

@compute @workgroup_size(176)
fn classify(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let index = params.first_block + group_index(id);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  let styled = countOneBits(block.styled);
  for (var first = 0u; first < 32u; first += 16u) {
    if (lane < block.parts && ((block.styled >> lane) & 1u) == 1u) {
      let rank = countOneBits(block.styled & ((1u << lane) - 1u));
      if (rank >= first && rank < first + 16u) { chosen[rank - first] = lane; }
    }
    workgroupBarrier();
    let count = min(styled, first + 16u) - min(styled, first);
    for (var at = lane; at < count * 16u; at += 176u) {
      let part = chosen[at / 16u];
      let q = at & 7u;
      var v = leaves[(block.part + part) * 8u + q];
      if ((at & 8u) != 0u) { v = contexts[(block.part + part - params.first_part) * 8u + q]; }
      inputs[at / 16u * 20u + (at & 15u)] = v;
    }
    workgroupBarrier();
    if (lane < count * 4u) {
      let at = lane / 4u * 20u;
      let q = lane & 3u;
      var v = vec4f();
      for (var c = 0u; c < 16u; c++) { v += matrix(LEXICAL + q * 16u + c) * load(inputs[at + c]); }
      inputs[at + 16u + q] = store(sigmoid(v * LEXICAL_SCALE + vectors[LEXICAL_BIAS + q]));
    }
    workgroupBarrier();
    // Each thread computes four units for four parts, so every weight it loads serves all four.
    let q = lane % 44u;
    let part = lane / 44u * 4u;
    if (part < count) {
      var a = vec4f();
      var b = vec4f();
      var c = vec4f();
      var d = vec4f();
      for (var i = 0u; i < 20u; i++) {
        let weights = matrix(HIDDEN + q * 20u + i);
        let at = part * 20u + i;
        a += weights * load(inputs[at]);
        b += weights * load(inputs[at + 20u]);
        c += weights * load(inputs[at + 40u]);
        d += weights * load(inputs[at + 60u]);
      }
      let at = part * 44u + q;
      let bias = vectors[HIDDEN_BIAS + q];
      hidden[at] = store(tanh(a * HIDDEN_SCALE + bias));
      hidden[at + 44u] = store(tanh(b * HIDDEN_SCALE + bias));
      hidden[at + 88u] = store(tanh(c * HIDDEN_SCALE + bias));
      hidden[at + 132u] = store(tanh(d * HIDDEN_SCALE + bias));
    }
    workgroupBarrier();
    if (lane < count * 3u) {
      var v = vec4f();
      for (var c = 0u; c < 44u; c++) { v += matrix(OUTPUT + lane % 3u * 44u + c) * load(hidden[lane / 3u * 44u + c]); }
      scores[lane] = v * OUTPUT_SCALE + vectors[OUTPUT_BIAS + lane % 3u];
    }
    workgroupBarrier();
    if (lane < count) {
      var best = 0u;
      var most = scores[lane * 3u].x;
      for (var kind = 1u; kind < 9u; kind++) {
        let score = scores[lane * 3u + kind / 4u][kind & 3u];
        if (score > most) { most = score; best = kind; }
      }
      var total = 0.0;
      for (var kind = 0u; kind < 9u; kind++) { total += exp(scores[lane * 3u + kind / 4u][kind & 3u] - most); }
      // The class, and its softmax probability in sixteenths, rounded down.
      label(block.part + chosen[lane], best | (min(15u, u32(16.0 / total)) << 4u));
    }
    workgroupBarrier();
  }
  // Whitespace is plain, with full confidence.
  if (lane < block.parts && ((block.styled >> lane) & 1u) == 0u) { label(block.part + lane, 240u); }
}
fn label(part: u32, value: u32) { _ = atomicOr(&labels[part / 4u], value << (part % 4u * 8u)); }
