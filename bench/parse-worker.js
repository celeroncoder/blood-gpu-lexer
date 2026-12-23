// Times calls of one bundle in a fresh worker, and where the CPU part of each call goes. The phases
// are read off the WebGPU calls that every version makes, so the bundles run exactly as shipped.

let started = 0;
let submitted = 0;
let mapped = 0;
let building = 0;

const { submit } = GPUQueue.prototype;
GPUQueue.prototype.submit = function (buffers) {
  // The CPU work before the first submission is what holds up the GPU.
  submitted ||= performance.now() - started;
  return submit.call(this, buffers);
};
const { mapAsync, unmap } = GPUBuffer.prototype;
GPUBuffer.prototype.mapAsync = async function (...options) {
  await mapAsync.apply(this, options);
  mapped = performance.now();
};
GPUBuffer.prototype.unmap = function () {
  // Between a chunk's labels arriving and their buffer being released, its spans are built.
  building += performance.now() - mapped;
  return unmap.call(this);
};

self.onmessage = async ({ data: { bundle, sources, calls } }) => {
  try {
    const loading = performance.now();
    const { parse } = await import(bundle);
    const load = performance.now() - loading;
    const times = [];
    const prepare = [];
    const spans = [];
    let count = 0;
    for (let call = 0; call < calls; call++) {
      submitted = building = 0;
      started = performance.now();
      const results = sources.length > 1 ? await Promise.all(sources.map(parse)) : [await parse(sources[0])];
      times.push(performance.now() - started);
      prepare.push(submitted);
      spans.push(building);
      count = results.reduce((total, result) => total + result.length, 0);
    }
    self.postMessage({ load, times, prepare, spans, count });
  } catch (error) {
    self.postMessage({ error: error?.stack ?? String(error) });
  }
};
