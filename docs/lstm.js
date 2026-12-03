// The model and the data preparation, shared by the browser demo and the Node tests.
// sequence_modeling.py does the same in Python; the tests compare both.

const SMALLEST_STD = 1e-6;
const REPLAY_DAYS = 200;

/** A problem with the data that the reader can fix. */
export class DataError extends Error {}

function decode({ shape, data }) {
  const bytes = Uint8Array.from(atob(data), (letter) => letter.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  const values = new Float32Array(bytes.length / 4);
  for (let i = 0; i < values.length; i += 1) values[i] = view.getFloat32(i * 4, true);
  if (values.length !== shape.reduce((size, side) => size * side, 1)) {
    throw new Error('wrong size');
  }
  return { shape, values };
}

export function readModel(json) {
  try {
    const layers = json.layers.map((layer) => ({
      type: layer.type,
      kernel: decode(layer.kernel),
      recurrent: layer.recurrent && decode(layer.recurrent),
      bias: decode(layer.bias),
    }));
    return { lookback: json.lookback, layers };
  } catch {
    throw new Error('The model file is damaged.');
  }
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

/** One LSTM layer. Takes and returns one row of numbers per step. */
function lstm({ kernel, recurrent, bias }, steps) {
  const [inputs, width] = kernel.shape;
  const units = width / 4;
  let hidden = new Float64Array(units);
  const cell = new Float64Array(units);
  const gates = new Float64Array(width);

  return steps.map((step) => {
    gates.set(bias.values);
    for (let i = 0; i < inputs; i += 1) {
      for (let j = 0; j < width; j += 1) gates[j] += step[i] * kernel.values[i * width + j];
    }
    for (let i = 0; i < units; i += 1) {
      for (let j = 0; j < width; j += 1) gates[j] += hidden[i] * recurrent.values[i * width + j];
    }
    // Keras keeps the input, forget, cell and output parts in this order.
    const next = new Float64Array(units);
    for (let u = 0; u < units; u += 1) {
      const input = sigmoid(gates[u]);
      const forget = sigmoid(gates[units + u]);
      const candidate = Math.tanh(gates[2 * units + u]);
      const output = sigmoid(gates[3 * units + u]);
      cell[u] = forget * cell[u] + input * candidate;
      next[u] = output * Math.tanh(cell[u]);
    }
    hidden = next;
    return next;
  });
}

/** The scaled return that the model guesses after a window of scaled returns. */
export function predictReturn(model, window) {
  const [first, second, dense] = model.layers;
  const last = lstm(second, lstm(first, Array.from(window, (value) => [value]))).at(-1);
  return last.reduce((sum, value, i) => sum + value * dense.kernel.values[i], dense.bias.values[0]);
}

export function logReturns(close) {
  return close.slice(1).map((value, i) => Math.log(value) - Math.log(close[i]));
}

/** Mean and standard deviation of the first `end` returns only. */
export function fitStandardizer(returns, end) {
  const known = returns.slice(0, end);
  const mean = known.reduce((sum, value) => sum + value, 0) / known.length;
  const std = Math.sqrt(known.reduce((sum, value) => sum + (value - mean) ** 2, 0) / known.length);
  if (!(std > SMALLEST_STD && std < Infinity)) {
    throw new DataError('The first prices never change, or grow at a fixed rate, so there is nothing to model.');
  }
  return { mean, std };
}

export function priceErrors(actual, forecast) {
  const errors = actual.map((value, i) => value - forecast[i]);
  const average = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
  return {
    mae: average(errors.map(Math.abs)),
    rmse: Math.sqrt(average(errors.map((value) => value * value))),
  };
}

/** Guess each of the last days from the days before it. Pauses now and then so the page stays alive. */
export async function replay(model, close, pause = async () => {}) {
  const { lookback } = model;
  if (close.length < lookback + 2) {
    throw new DataError(`The demo needs at least ${lookback + 2} closing prices. This data has ${close.length}.`);
  }
  const start = Math.max(lookback + 1, Math.trunc(close.length * 0.7), close.length - REPLAY_DAYS);
  const returns = logReturns(close);
  // Only prices before the replay set its scale.
  const { mean, std } = fitStandardizer(returns, start - 1);
  const scaled = Float32Array.from(returns, (value) => (value - mean) / std);
  const predictions = [];
  for (let target = start; target < close.length; target += 1) {
    if ((target - start) % 10 === 0) await pause();
    const window = scaled.subarray(target - 1 - lookback, target - 1);
    predictions.push(close[target - 1] * Math.exp(predictReturn(model, window) * std + mean));
  }
  const actual = close.slice(start);
  const previous = close.slice(start - 1, -1);
  return {
    start,
    mean,
    std,
    actual,
    previous,
    predictions,
    lstm: priceErrors(actual, predictions),
    previousClose: priceErrors(actual, previous),
  };
}

function splitCsv(text) {
  const rows = [];
  let row = [];
  let cell = '';
  let quoted = false;
  let line = 1;
  const endCell = () => { row.push(cell.trim()); cell = ''; };
  const endRow = () => { endCell(); if (row.some(Boolean)) rows.push({ line, cells: row }); row = []; };

  for (let i = 0; i < text.length; i += 1) {
    const letter = text[i];
    if (quoted) {
      if (letter === '"' && text[i + 1] === '"') { cell += '"'; i += 1; }
      else if (letter === '"') quoted = false;
      else { cell += letter; if (letter === '\n') line += 1; }
    } else if (letter === '"' && cell === '') quoted = true;
    else if (letter === ',') endCell();
    else if (letter === '\n' || letter === '\r') {
      endRow();
      if (letter === '\r' && text[i + 1] === '\n') i += 1;
      line += 1;
    } else cell += letter;
  }
  if (quoted) throw new DataError('The file has a quotation mark that is never closed.');
  if (cell || row.length) endRow();
  return rows;
}

const DATE = /^(\d{4})-(\d{2})-(\d{2})([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?\s*(Z|[+-]\d{2}:?\d{2})?)?$/;
const PRICE = /^\+?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;

function isDate(text) {
  const parts = DATE.exec(text);
  if (!parts) return false;
  const [year, month, day] = parts.slice(1, 4).map(Number);
  const date = new Date(Date.UTC(year, month - 1, day));
  return year >= 1678 && year <= 2261 && date.getUTCMonth() === month - 1 && date.getUTCDate() === day;
}

function isPrice(text) {
  const value = Number(text);
  return PRICE.test(text) && value > 0 && value < Infinity;
}

/** Reads the Date and Close columns of a CSV, or of a file saved from yfinance. */
export function readPrices(text) {
  const rows = splitCsv(text.replace(/^﻿/, ''));
  if (rows.length === 0) throw new DataError('The file is empty.');

  let header = rows[0].cells;
  const body = rows.slice(1);
  let tickers;
  if (body.length > 0 && [header[0], body[0].cells[0]].sort().join() === 'Price,Ticker') {
    let names = header.slice(1);
    tickers = body.shift().cells.slice(1);
    if (header[0] === 'Ticker') [names, tickers] = [tickers, names];
    header = ['Date', ...names];
    if (body.length > 0 && body[0].cells[0] === 'Date') body.shift();
  } else {
    const columns = header.flatMap((name, i) => (['ticker', 'symbol'].includes(name.toLowerCase()) ? [i] : []));
    tickers = new Set();
    for (const { cells } of body) for (const i of columns) tickers.add(cells[i]);
  }
  tickers = [...new Set(tickers)].filter(Boolean);
  if (tickers.length > 1) throw new DataError(`The file holds several tickers (${tickers.slice(0, 5).join(', ')}). Use one ticker per file.`);

  const missing = ['Date', 'Close'].filter((name) => !header.includes(name));
  if (missing.length > 0) throw new DataError(`The first line has no ${missing.join(' or ')} column.`);
  const count = (name) => header.filter((other) => other === name).length;
  if (count('Date') > 1 || count('Close') > 1) throw new DataError('The file has more than one Date or Close column.');
  const adjusted = header.find((name) => /adj/i.test(name) && /close/i.test(name));
  if (adjusted) throw new DataError(`The file has both Close and ${adjusted}. Keep the one you want and name it Close.`);

  const [dayColumn, closeColumn] = [header.indexOf('Date'), header.indexOf('Close')];
  const bad = [];
  const found = [];
  for (const { line, cells } of body) {
    const day = cells[dayColumn] ?? '';
    const close = cells[closeColumn] ?? '';
    if (cells.slice(header.length).some(Boolean)) bad.push(`line ${line} has more cells than the first line`);
    else if (!isDate(day)) bad.push(`line ${line} has an unreadable date: "${day.slice(0, 40)}"`);
    else if (['', 'nan', 'null'].includes(close.toLowerCase())) continue;
    else if (!isPrice(close)) bad.push(`line ${line} has an unusable price: "${close.slice(0, 40)}"`);
    else found.push({ text: day, date: day.slice(0, 10), close: Number(close) });
  }
  if (bad.length > 0) {
    throw new DataError(`The file has ${bad.length} bad row(s). The first: ${bad[0]}. Write dates as YYYY-MM-DD and prices as plain numbers above zero, such as 1234.5.`);
  }
  if (new Set(found.map(({ text: full }) => full)).size > new Set(found.map(({ date }) => date)).size) {
    throw new DataError('The file has several times for one day. Use one closing price per day.');
  }

  // If the same date appears twice, the last row counts.
  const closes = new Map(found.map(({ date, close }) => [date, close]));
  if (closes.size === 0) throw new DataError('No observations: the file has no closing prices.');
  const dates = [...closes.keys()].sort();
  return { dates, close: dates.map((date) => closes.get(date)) };
}
