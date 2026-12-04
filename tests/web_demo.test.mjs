import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { DataError, predictReturn, readModel, readPrices, replay } from '../docs/lstm.js';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
const model = readModel(JSON.parse(read('../docs/model.json')));
const sample = readPrices(read('../docs/sample.csv'));
const reference = JSON.parse(read('fixtures/web_reference.json'));

function assertClose(actual, expected, tolerance, name) {
  assert.ok(Math.abs(actual - expected) <= tolerance * Math.abs(expected), `${name}: ${actual} is not ${expected}`);
}

for (const [name, days] of [['sample', 420], ['short', 130], ['rounding', 170]]) {
  const close = sample.close.slice(0, days);
  test(`the guesses for the ${name} prices match the Python model`, async () => {
    const expected = reference[name];
    const result = await replay(model, close);
    assert.equal(result.start, expected.start);
    assertClose(result.mean, expected.mean, 1e-9, 'mean');
    assertClose(result.std, expected.std, 1e-9, 'std');
    assert.equal(result.predictions.length, expected.predictions.length);
    result.predictions.forEach((value, i) => assertClose(value, expected.predictions[i], 1e-7, `day ${i}`));
    for (const error of ['mae', 'rmse']) {
      assertClose(result.lstm[error], expected.lstm[error], 1e-6, error);
      assertClose(result.previousClose[error], expected.previous_close[error], 1e-12, error);
    }
  });
}

test('a guess uses the order of its window', () => {
  const window = Float32Array.from({ length: 100 }, (_, i) => Math.sin(i));
  assert.notEqual(predictReturn(model, window), predictReturn(model, window.toReversed()));
});

test('a later price changes no earlier guess', async () => {
  const changed = [...sample.close];
  changed[changed.length - 1] *= 3;
  const before = await replay(model, sample.close);
  const after = await replay(model, changed);
  assert.deepEqual(after.predictions, before.predictions);
  assert.notEqual(after.lstm.mae, before.lstm.mae);
});

test('too few prices and prices that never change are refused', async () => {
  await assert.rejects(replay(model, sample.close.slice(0, 101)), /at least 102/);
  assert.equal((await replay(model, sample.close.slice(0, 102))).predictions.length, 1);
  await assert.rejects(replay(model, Array(300).fill(10)), DataError);
});

test('a long history is replayed for its last 200 days', async () => {
  const close = Array.from({ length: 5000 }, (_, i) => 100 + Math.sin(i / 5) + i / 100);
  const result = await replay(model, close);
  assert.equal(result.start, 4800);
  assert.equal(result.predictions.length, 200);
});

for (const { name, text, rows, error } of JSON.parse(read('fixtures/csv_cases.json'))) {
  test(`CSV: ${name}`, () => {
    if (error) {
      assert.throws(() => readPrices(text), (thrown) => thrown instanceof DataError && thrown.message.includes(error));
    } else {
      const { dates, close } = readPrices(text);
      assert.deepEqual(dates.map((date, i) => [date, close[i]]), rows);
    }
  });
}

test('a quotation mark that is never closed is refused', () => {
  assert.throws(() => readPrices('Date,Close\n"2024-01-02,10\n'), DataError);
});

test('a damaged model file is refused', () => {
  const json = JSON.parse(read('../docs/model.json'));
  json.layers[0].kernel.data = json.layers[0].kernel.data.slice(4);
  assert.throws(() => readModel(json), /damaged/);
  assert.throws(() => readModel({ layers: [{ type: 'LSTM' }] }), /damaged/);
});

test('the page loads nothing from other sites', () => {
  const page = read('../docs/index.html');
  assert.match(page, /Content-Security-Policy" content="default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'/);
  for (const [, link] of page.matchAll(/(?:src|<link rel="stylesheet" href)="([^"]+)"/g)) {
    assert.doesNotMatch(link, /:\/\//);
  }
  const ids = [...page.matchAll(/ id="([^"]+)"/g)].map(([, id]) => id);
  assert.equal(new Set(ids).size, ids.length);
  for (const [, id] of read('../docs/demo.js').matchAll(/byId\('([^']+)'\)/g)) assert.ok(ids.includes(id), id);
});
