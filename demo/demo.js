import { parse } from "../dist/index.js";

const samples = {
  JavaScript: `// Emoji and accents keep their UTF-16 offsets: 👍 café
export async function greet(name = "world", times = 3) {
  const greeting = \`Hello, \${name.trim() ?? "you"}!\`;
  for (let i = 0; i < times; i++) console.log(greeting);
  return new Map([[name, /\\d+/.test(name) ? 0xff : null]]);
}
`,
  Python: `@dataclass
class Point:
    """A point on a plane."""
    x: float = 0.0
    y: float = 0.0

    def scale(self, by: int) -> "Point":
        # Returns a new point
        return Point(self.x * by, self.y * by)
`,
  Rust: `/// Sums the even numbers.
pub fn sum_even(values: &[u64]) -> Option<u64> {
    let mut total = 0;
    for v in values.iter().filter(|v| *v % 2 == 0) {
        total += v;
    }
    if total > 0 { Some(total) } else { None }
}
`,
  CSS: `/* Card */
.card:hover > .title {
  color: #1f6feb;
  margin: 0 auto 1.5rem;
  background: url("card.png") no-repeat;
}
`,
};

const $ = (id) => document.getElementById(id);
const source = $("source");
const output = $("output");
const status = $("status");
let latest = 0;

async function render() {
  const turn = ++latest;
  const code = source.value;
  try {
    const started = performance.now();
    const spans = await parse(code);
    const elapsed = performance.now() - started;
    if (turn !== latest) return;
    output.replaceChildren(...spans.map(({ type, start, end, confidence }) => {
      const element = document.createElement("span");
      element.className = type;
      element.title = `${type}, confidence ${confidence}`;
      element.textContent = code.slice(start, end);
      return element;
    }));
    status.textContent = `${spans.length} spans in ${elapsed.toFixed(1)} ms`;
  } catch (error) {
    if (turn === latest) status.textContent = error.message;
  }
}

async function compare() {
  const code = source.value;
  status.textContent = "Comparing…";
  try {
    const original = await import("../build/original.js");
    const [a, b] = [await parse(code), await original.parse(code)];
    const [x, y] = [a, b].map((spans) => spans.flatMap(({ type, start, end }) => Array(end - start).fill(type)));
    const different = x.filter((type, at) => type !== y[at]).length;
    status.textContent = different ? `${different} of ${code.length} characters differ from the original`
      : `Same as the original: ${a.length} spans`;
  } catch (error) {
    status.textContent = error.message;
  }
}

$("sample").append(...Object.keys(samples).map((name) => new Option(name)));
$("sample").addEventListener("change", () => {
  source.value = samples[$("sample").value];
  render();
});
$("compare").addEventListener("click", compare);
source.addEventListener("input", render);
source.value = samples.JavaScript;
render();
