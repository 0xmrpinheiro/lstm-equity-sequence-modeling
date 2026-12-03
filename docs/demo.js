import { DataError, readModel, readPrices, replay } from './lstm.js';

const byId = (id) => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const MARGIN = { left: 66, right: 14, top: 14, bottom: 34 };
const MAX_FILE_BYTES = 5_000_000;
/** Only the newest run may change the page. */
let run = 0;
let redraw = () => {};
/** The day that each chart shows, as a place in its list of dates. */
let chosen = {};

function svgNode(name, attributes, text) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

const error = (value) => (value < 0.01 ? value.toPrecision(4) : value.toFixed(4));
const format = (value) => value.toLocaleString('en-US', { maximumSignificantDigits: 6 });

/** Round numbers that cover the range. */
function ticksFor(low, high) {
  const rough = (high - low || Math.abs(high) || 1) / 5;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((n) => n * power).find((size) => size >= rough);
  const ticks = [];
  for (let n = Math.ceil(low / step); n * step <= high; n += 1) ticks.push(n * step);
  return ticks;
}

/** Draws lines over the same dates. The pointer or the arrow keys choose the day whose values are shown. */
function drawChart(name, dates, series) {
  const svg = byId(`${name}-chart`);
  const readout = byId(`${name}-readout`);
  const { left, right, top, bottom } = MARGIN;
  // One unit is one pixel, so the labels stay readable on a phone.
  const width = Math.max(260, svg.clientWidth);
  const height = width < 600 ? 240 : 330;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const all = series.flatMap(({ values }) => values);
  const low = all.reduce((a, b) => Math.min(a, b));
  const high = all.reduce((a, b) => Math.max(a, b));
  const pad = (high - low) * 0.05 || Math.abs(high) * 0.05 || 1;
  const [bottomValue, topValue] = [low - pad, high + pad];
  const x = (i) => left + (i / Math.max(1, dates.length - 1)) * (width - left - right);
  const y = (value) => top + ((topValue - value) / (topValue - bottomValue)) * (height - top - bottom);

  const nodes = [];
  for (const tick of ticksFor(bottomValue, topValue)) {
    nodes.push(
      svgNode('line', { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: 'gridline' }),
      svgNode('text', { x: left - 8, y: y(tick) + 4, 'text-anchor': 'end' }, format(tick)),
    );
  }
  for (const share of width < 300 ? [0, 1] : width < 600 ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1]) {
    const i = Math.round(share * (dates.length - 1));
    const anchor = share === 0 ? 'start' : share === 1 ? 'end' : 'middle';
    nodes.push(svgNode('text', { x: x(i), y: height - 10, 'text-anchor': anchor }, dates[i]));
  }
  for (const { values, className } of series) {
    const path = values.map((value, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(value).toFixed(1)}`).join('');
    nodes.push(svgNode('path', { d: path, class: `line ${className}` }));
  }
  const marker = svgNode('line', { y1: top, y2: height - bottom, class: 'marker', visibility: 'hidden' });
  nodes.push(marker);
  svg.replaceChildren(...nodes);

  const last = dates.length - 1;
  const show = (wanted) => {
    const i = Math.min(last, Math.max(0, wanted));
    chosen[name] = i;
    marker.setAttribute('x1', x(i));
    marker.setAttribute('x2', x(i));
    marker.setAttribute('visibility', 'visible');
    readout.textContent = `${dates[i]}: ${series.map(({ label, values }) => `${label} ${format(values[i])}`).join(' · ')}`;
    svg.setAttribute('aria-valuenow', i + 1);
    svg.setAttribute('aria-valuetext', readout.textContent);
  };
  svg.setAttribute('aria-valuemin', 1);
  svg.setAttribute('aria-valuemax', dates.length);
  const showPointed = (event) => {
    const box = svg.getBoundingClientRect();
    const at = ((event.clientX - box.left) / box.width) * width;
    const share = (at - left) / (width - left - right);
    show(Math.round(share * last));
  };
  svg.onpointermove = showPointed;
  svg.onpointerdown = showPointed;
  svg.onkeydown = (event) => {
    const now = chosen[name];
    const next = {
      ArrowLeft: now - 1, ArrowDown: now - 1, ArrowRight: now + 1, ArrowUp: now + 1,
      PageDown: now - 20, PageUp: now + 20, Home: 0, End: last,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    show(next);
  };
  show(chosen[name] ?? last);
}

function fillTable(id, rows) {
  byId(id).replaceChildren(...rows.map(([name, ...values]) => {
    const row = document.createElement('tr');
    const head = document.createElement('th');
    head.scope = 'row';
    head.textContent = name;
    row.append(head, ...values.map((value) => {
      const cell = document.createElement('td');
      cell.textContent = value;
      return cell;
    }));
    return row;
  }));
}

function showStatus(text, isError = false) {
  byId('status').textContent = text;
  byId('status').classList.toggle('error', isError);
}

async function load(path, type) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} could not be loaded (${response.status}).`);
  return response[type]();
}

let modelRequest;
function getModel() {
  modelRequest ??= load('model.json', 'json').then(readModel);
  // A failed download may work the next time.
  modelRequest.catch(() => { modelRequest = undefined; });
  return modelRequest;
}

async function show(note, getText) {
  run += 1;
  const mine = run;
  byId('results').hidden = true;
  showStatus('Running the model in your browser…');
  try {
    const prices = readPrices(await getText());
    const model = await getModel();
    const result = await replay(model, prices.close, () => new Promise((done) => { setTimeout(done); }));
    if (mine !== run) return;

    byId('results').hidden = false;
    const dates = prices.dates.slice(result.start);
    redraw = () => {
      drawChart('price', prices.dates, [{ label: 'Close', values: prices.close, className: 'observed' }]);
      drawChart('replay', dates, [
        { label: 'Observed', values: result.actual, className: 'observed' },
        { label: 'Previous close', values: result.previous, className: 'previous' },
        { label: 'LSTM', values: result.predictions, className: 'lstm' },
      ]);
    };
    chosen = {};
    redraw();
    fillTable('replay-errors', [
      ['LSTM', error(result.lstm.mae), error(result.lstm.rmse)],
      ['Previous close', error(result.previousClose.mae), error(result.previousClose.rmse)],
    ]);
    byId('replay-days').textContent = String(dates.length);
    showStatus(note);
  } catch (problem) {
    if (mine !== run) return;
    showStatus(problem instanceof DataError ? problem.message : `Something went wrong: ${problem.message}`, true);
    if (!(problem instanceof DataError)) console.error(problem);
  }
}

function showSample() {
  byId('file').value = '';
  return show(
    'These are made-up prices, not a real stock. Their noise averages out by design, so the LSTM can look better here than on real prices.',
    () => load('sample.csv', 'text'),
  );
}

function showFile() {
  const [file] = byId('file').files;
  if (!file) return;
  show(`Your file: ${file.name}. It stays on your computer.`, async () => {
    if (file.size > MAX_FILE_BYTES) throw new DataError('The file is larger than 5 MB.');
    try {
      return new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer());
    } catch (problem) {
      if (problem instanceof TypeError) throw new DataError('The file is not UTF-8 text. Save it again as a UTF-8 CSV.');
      throw problem;
    }
  });
}

async function showTest() {
  try {
    const { baselines, lstm_runs: runs } = await load('results/msft-2000-2024.json', 'json');
    const base = baselines['Previous close'].mae;
    const row = (name, { mae, rmse }) => [name, `$${mae.toFixed(3)}`, `$${rmse.toFixed(3)}`, (mae / base).toFixed(4)];
    fillTable('test-errors', [
      row('Previous close (guess no change)', baselines['Previous close']),
      row('Drift (guess the average change)', baselines.Drift),
      ...runs.map((result) => row(`LSTM, seed ${result.seed}`, result)),
    ]);
  } catch (problem) {
    byId('test-note').textContent = `The test results could not be loaded: ${problem.message}`;
  }
}

byId('sample').addEventListener('click', showSample);
byId('file').addEventListener('change', showFile);
// Without this, choosing the same file again after correcting it would do nothing.
byId('file').addEventListener('click', () => { byId('file').value = ''; });
window.addEventListener('resize', () => { if (!byId('results').hidden) redraw(); });
showTest();
showSample();
