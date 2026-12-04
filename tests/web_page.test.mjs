// Runs docs/demo.js with a stand-in for the browser page.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const read = (path) => readFileSync(new URL(`../docs/${path}`, import.meta.url), 'utf8');

class FakeNode {
  constructor(id) {
    Object.assign(this, { id, children: [], listeners: {}, attributes: {}, classes: new Set(), clientWidth: 900, hidden: true });
    this.classList = { toggle: (name, on) => (on ? this.classes.add(name) : this.classes.delete(name)) };
  }
  set textContent(text) { this.text = String(text); }
  get textContent() { return this.text ?? this.children.map((child) => child.textContent).join('|'); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getBoundingClientRect() { return { left: 0, width: this.clientWidth }; }
  addEventListener(name, listener) { this.listeners[name] = listener; }
}

const nodes = new Map([...read('index.html').matchAll(/ id="([^"]+)"/g)].map(([, id]) => [id, new FakeNode(id)]));
const byId = (id) => nodes.get(id);
const failing = new Set();
const windowListeners = {};
Object.assign(globalThis, {
  document: {
    getElementById: (id) => nodes.get(id) ?? null,
    createElement: () => new FakeNode(),
    createElementNS: () => new FakeNode(),
  },
  window: { addEventListener: (name, listener) => { windowListeners[name] = listener; } },
  fetch: async (path) => (failing.has(path)
    ? new Response('', { status: 404 })
    : new Response(read(path))),
});

async function settled() {
  for (let i = 0; i < 600; i += 1) {
    await new Promise((done) => { setTimeout(done, 10); });
    if (!/^(Running|Loading)/.test(byId('status').textContent)) return byId('status').textContent;
  }
  throw new Error('The page never finished.');
}
function choose(name, text) {
  byId('file').files = [new File([text], name)];
  byId('file').listeners.change();
}
const rows = (id) => byId(id).children.map((row) => row.children.map((cell) => cell.textContent));
const key = (chart, name) => byId(chart).onkeydown({ key: name, preventDefault() {} });

test('the page', async (t) => {
  byId('status').textContent = 'Loading…';
  await import('../docs/demo.js');

  await t.test('shows the sample and the fair test', async () => {
    assert.match(await settled(), /made-up/);
    assert.equal(byId('results').hidden, false);
    const { sample } = JSON.parse(readFileSync(new URL('fixtures/web_reference.json', import.meta.url), 'utf8'));
    assert.deepEqual(rows('replay-errors'), [
      ['LSTM', sample.lstm.mae.toFixed(4), sample.lstm.rmse.toFixed(4)],
      ['Previous close', sample.previous_close.mae.toFixed(4), sample.previous_close.rmse.toFixed(4)],
    ]);
    const fair = rows('test-errors');
    assert.equal(fair.length, 7);
    assert.deepEqual(fair[0], ['Previous close (guess no change)', '$3.622', '$4.770', '1.0000']);
    assert.deepEqual(fair[2], ['LSTM, seed 41', '$3.625', '$4.763', '1.0008']);
  });

  await t.test('shows the day that the pointer or the keys choose, also after a resize', () => {
    assert.match(byId('price-readout').textContent, /^2024-08-09: Close 143\.728$/);
    key('price-chart', 'Home');
    assert.match(byId('price-readout').textContent, /^2023-01-02/);
    key('price-chart', 'ArrowLeft');
    key('price-chart', 'ArrowRight');
    const chosen = byId('price-readout').textContent;
    assert.match(chosen, /^2023-01-03/);
    assert.equal(byId('price-chart').attributes['aria-valuetext'], chosen);
    windowListeners.resize();
    assert.equal(byId('price-readout').textContent, chosen);
    byId('price-chart').onpointerdown({ clientX: 5000 });
    assert.match(byId('price-readout').textContent, /^2024-08-09/);
  });

  await t.test('only the newest choice changes the page', async () => {
    choose('first.csv', read('sample.csv'));
    choose('bad.csv', 'Date,Close\n01/02/2024,5\n');
    assert.match(await settled(), /unreadable date: "01\/02\/2024"/);
    assert.ok(byId('status').classes.has('error'));
    await new Promise((done) => { setTimeout(done, 2500); });
    assert.match(byId('status').textContent, /unreadable date/);
    assert.equal(byId('results').hidden, true);

    choose('mine.csv', read('sample.csv'));
    assert.equal(await settled(), 'Your file: mine.csv. It stays on your computer.');
    assert.ok(!byId('status').classes.has('error'));
    assert.equal(byId('results').hidden, false);
  });

  await t.test('the same file can be chosen again', () => {
    byId('file').value = 'C:\\fakepath\\mine.csv';
    byId('file').listeners.click();
    assert.equal(byId('file').value, '');
  });

  await t.test('says what went wrong', async () => {
    for (const [file, problem] of [
      [new Uint8Array([0xff, 0xfe, 0x41]), /not UTF-8/],
      [new Uint8Array(5_000_001), /larger than 5 MB/],
      ['', /empty/],
    ]) {
      choose('x.csv', file);
      assert.match(await settled(), problem);
    }
    failing.add('sample.csv');
    byId('sample').listeners.click();
    assert.match(await settled(), /sample\.csv could not be loaded \(404\)/);
    failing.clear();
    byId('sample').listeners.click();
    assert.match(await settled(), /made-up/);
  });
});
