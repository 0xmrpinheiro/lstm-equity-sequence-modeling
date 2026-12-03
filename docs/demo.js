import { DataError, readModel, readPrices, replay } from './lstm.js';

const byId = (id) => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const MARGIN = { left: 66, right: 14, top: 14, bottom: 34 };
const MAX_FILE_BYTES = 5_000_000;
/** Only the newest run may change the page. */
let run = 0;
let redraw = () => {};

function svgNode(name, attributes, text) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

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

/** Draws lines over the same dates. Moving over the chart shows the values of one day. */
function drawChart(name, dates, series, description) {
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

  const nodes = [svgNode('desc', {}, description)];
  for (const tick of ticksFor(bottomValue, topValue)) {
    nodes.push(
      svgNode('line', { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: 'gridline' }),
      svgNode('text', { x: left - 8, y: y(tick) + 4, 'text-anchor': 'end' }, format(tick)),
    );
  }
  for (const share of width < 600 ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1]) {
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

  const show = (i) => {
    marker.setAttribute('x1', x(i));
    marker.setAttribute('x2', x(i));
    marker.setAttribute('visibility', 'visible');
    readout.textContent = `${dates[i]}: ${series.map(({ label, values }) => `${label} ${format(values[i])}`).join(' · ')}`;
  };
  svg.onpointermove = (event) => {
    const box = svg.getBoundingClientRect();
    const at = ((event.clientX - box.left) / box.width) * width;
    const share = (at - left) / (width - left - right);
    show(Math.min(dates.length - 1, Math.max(0, Math.round(share * (dates.length - 1)))));
  };
  show(dates.length - 1);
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
      drawChart('price', prices.dates, [{ label: 'Close', values: prices.close, className: 'observed' }],
        `Closing prices on ${prices.dates.length} days, from ${prices.dates[0]} to ${prices.dates.at(-1)}.`);
      drawChart('replay', dates, [
        { label: 'Observed', values: result.actual, className: 'observed' },
        { label: 'Previous close', values: result.previous, className: 'previous' },
        { label: 'LSTM', values: result.predictions, className: 'lstm' },
      ], `Observed close, previous close and LSTM guess on ${dates.length} days.`);
    };
    redraw();
    fillTable('replay-errors', [
      ['LSTM', result.lstm.mae.toFixed(4), result.lstm.rmse.toFixed(4)],
      ['Previous close', result.previousClose.mae.toFixed(4), result.previousClose.rmse.toFixed(4)],
    ]);
    byId('replay-days').textContent = String(dates.length);
    showStatus(note);
  } catch (error) {
    if (mine !== run) return;
    showStatus(error instanceof DataError ? error.message : `Something went wrong: ${error.message}`, true);
    if (!(error instanceof DataError)) console.error(error);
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
    } catch (error) {
      if (error instanceof TypeError) throw new DataError('The file is not UTF-8 text. Save it again as a UTF-8 CSV.');
      throw error;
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
  } catch (error) {
    byId('test-note').textContent = `The test results could not be loaded: ${error.message}`;
  }
}

byId('sample').addEventListener('click', showSample);
byId('file').addEventListener('change', showFile);
window.addEventListener('resize', () => { if (!byId('results').hidden) redraw(); });
showTest();
showSample();
