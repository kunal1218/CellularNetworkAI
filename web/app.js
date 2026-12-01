const ui = Object.fromEntries([
  'play', 'play-icon', 'restart', 'seed', 'speed', 'playhead', 'playhead-time', 'duration', 'scenario-meta',
  'notice', 'control-map', 'ppo-map', 'control-queue', 'ppo-queue', 'control-exited', 'ppo-exited',
  'control-mean', 'ppo-mean', 'arrivals', 'queue-chart', 'result', 'checkpoint', 'ppo-description',
  'benchmark', 'benchmark-summary', 'benchmark-rows', 'benchmark-interval',
].map(id => [id, document.getElementById(id)]));

const colors = { control: '#ffb176', ppo: '#83edb8' };
const dataUrl = name => new URL('./data/' + name, import.meta.url);
const runs = new Map();
const surfaces = new WeakMap();
let manifest, map, replay, duration, time = 0, rate = 1;
let playing = false, request = 0, animation = 0, lastTick = null;

async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('Replay request returned ' + response.status);
  return response.json();
}

function surface(canvas) {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const bounds = canvas.getBoundingClientRect();
  const width = Math.max(1, Math.round(bounds.width));
  const height = Math.max(1, Math.round(bounds.height));
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const measurement = { ctx, width, height };
  surfaces.set(canvas, measurement);
  return measurement;
}

function staticMap(layout) {
  const canvas = document.createElement('canvas');
  canvas.width = layout.width;
  canvas.height = layout.height;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#182321';
  ctx.fillRect(0, 0, layout.width, layout.height);
  const xRoads = [...new Set(layout.intersections.map(point => point[0]))];
  const yRoads = [...new Set(layout.intersections.map(point => point[1]))];
  const road = layout.roadWidth;

  // Faint building footprints help distinguish city blocks without changing the model geometry.
  ctx.fillStyle = '#22302c';
  for (let row = 0; row < yRoads.length - 1; row++) {
    for (let col = 0; col < xRoads.length - 1; col++) {
      const left = xRoads[col] + road / 2 + 12;
      const top = yRoads[row] + road / 2 + 12;
      const blockWidth = xRoads[col + 1] - xRoads[col] - road - 24;
      const blockHeight = yRoads[row + 1] - yRoads[row] - road - 24;
      ctx.fillRect(left, top, blockWidth * .54, blockHeight);
      ctx.fillRect(left + blockWidth * .63, top, blockWidth * .37, blockHeight * .56);
      ctx.fillRect(left + blockWidth * .63, top + blockHeight * .65, blockWidth * .37, blockHeight * .35);
    }
  }

  for (const [lineWidth, fill] of [[road + 3, '#374543'], [road, '#273434']]) {
    ctx.strokeStyle = fill;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    for (const x of xRoads) { ctx.moveTo(x, 0); ctx.lineTo(x, layout.height); }
    for (const y of yRoads) { ctx.moveTo(0, y); ctx.lineTo(layout.width, y); }
    ctx.stroke();
  }

  ctx.strokeStyle = '#52605a';
  ctx.lineWidth = 1;
  ctx.setLineDash([5, 7]);
  ctx.beginPath();
  for (const x of xRoads) { ctx.moveTo(x, 0); ctx.lineTo(x, layout.height); }
  for (const y of yRoads) { ctx.moveTo(0, y); ctx.lineTo(layout.width, y); }
  ctx.stroke();
  ctx.setLineDash([]);

  for (const [x, y] of layout.intersections) {
    ctx.fillStyle = '#303d3b';
    ctx.fillRect(x - road / 2, y - road / 2, road, road);
    ctx.strokeStyle = '#697770';
    ctx.beginPath();
    for (const sign of [-1, 1]) {
      ctx.moveTo(x + sign * 15, y - 6); ctx.lineTo(x + sign * 15, y + 6);
      ctx.moveTo(x - 6, y + sign * 15); ctx.lineTo(x + 6, y + sign * 15);
    }
    ctx.stroke();
  }
  return canvas;
}

function drawMap(canvas, current, after, blend) {
  const {ctx, width, height} = surfaces.get(canvas) ?? surface(canvas);
  ctx.save();
  ctx.scale(width / manifest.width, height / manifest.height);
  ctx.drawImage(map, 0, 0);

  // Bit i is 1 for east/west green and 0 for north/south green.
  ctx.fillStyle = colors.ppo;
  manifest.intersections.forEach(([x, y], index) => {
    if (current[2] & (1 << index)) {
      ctx.fillRect(x - 9, y - 9, 18, 3);
    } else {
      ctx.fillRect(x - 9, y - 9, 3, 18);
    }
  });

  const incoming = new Map(after[3].map(car => [car[0], car]));
  for (const [id, oldX, oldY, heading, stopped] of current[3]) {
    const target = incoming.get(id);
    const x = target ? oldX + (target[1] - oldX) * blend : oldX;
    const y = target ? oldY + (target[2] - oldY) * blend : oldY;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(heading * Math.PI / 2);
    ctx.fillStyle = stopped ? '#f8ba74' : '#e7eae3';
    ctx.fillRect(-4.3, -.5, 8.6, 4.8);
    ctx.fillStyle = stopped ? '#784821' : '#677671';
    ctx.fillRect(.8, .2, 1.4, 3.3);
    ctx.restore();
  }
  ctx.restore();
}

function drawChart() {
  const canvas = ui['queue-chart'];
  const { ctx, width, height } = surfaces.get(canvas) ?? surface(canvas);
  const left = 31, right = width - 10, top = 12, bottom = height - 23;
  const max = Math.max(...replay.frames.map(frame => Math.max(frame[2][0], frame[3][0])), 1);
  const increment = max > 15 ? Math.ceil(max / 40) * 10 : 5;
  const cap = Math.ceil(max / increment) * increment;
  const x = seconds => left + (right - left) * seconds / duration;
  const y = queue => bottom - (bottom - top) * queue / cap;
  ctx.clearRect(0, 0, width, height);
  ctx.font = '11px ui-monospace, monospace';
  ctx.strokeStyle = '#344141';
  ctx.fillStyle = '#a2b0ad';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let n = 0; n <= cap; n += increment) {
    ctx.beginPath(); ctx.moveTo(left, y(n)); ctx.lineTo(right, y(n)); ctx.stroke();
    ctx.fillText(n, left - 6, y(n));
  }
  ctx.textAlign = 'center';
  for (let i = 0; i <= 4; i++) {
    const seconds = duration * i / 4;
    ctx.fillText(Math.round(seconds) + 's', x(seconds), bottom + 15);
  }

  for (const [pane, color] of [[2, colors.control], [3, colors.ppo]]) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.65;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    replay.frames.forEach((frame, index) => {
      const method = index === 0 ? 'moveTo' : 'lineTo';
      ctx[method](x(frame[0] * manifest.dt), y(frame[pane][0]));
    });
    ctx.stroke();
  }
  ctx.strokeStyle = '#e9f4edaa';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(x(time), top); ctx.lineTo(x(time), bottom); ctx.stroke();
}

function formatTime(seconds, decimals = false) {
  const minutes = Math.floor(seconds / 60);
  const wholeSeconds = Math.floor(seconds % 60);
  const tenth = Math.floor(seconds * 10 + 1e-6) % 10;
  return minutes + ':' + String(wholeSeconds).padStart(2, '0') + (decimals ? '.' + tenth : '');
}

function indexAt(step) {
  const frames = replay.frames;
  let start = 0, end = frames.length - 1;
  while (start < end) {
    const mid = Math.ceil((start + end) / 2);
    if (frames[mid][0] <= step + 1e-8) start = mid;
    else end = mid - 1;
  }
  return start;
}

function update() {
  if (!replay) return;
  const step = time / manifest.dt;
  const index = indexAt(step);
  const frame = replay.frames[index];
  const after = replay.frames[index + 1] ?? frame;
  const blend = after[0] === frame[0] ? 0 : Math.max(0, (step - frame[0]) / (after[0] - frame[0]));
  for (const [name, pane] of [['control', 2], ['ppo', 3]]) {
    drawMap(ui[name + '-map'], frame[pane], after[pane], blend);
    ui[name + '-queue'].textContent = frame[pane][0];
    ui[name + '-exited'].textContent = frame[pane][1];
  }
  ui.playhead.value = time;
  ui.playhead.setAttribute('aria-valuetext', time.toFixed(1) + ' seconds');
  ui['playhead-time'].value = formatTime(time, true);
  ui.arrivals.textContent = frame[1] + ' shared arrivals';
  drawChart();
}

const playbackControls = [ui.play, ui.restart, ui.playhead, ui.speed];

function setPlaying(shouldPlay) {
  playing = shouldPlay;
  lastTick = null;
  ui.play.querySelector('span').textContent = playing ? 'Pause' : time >= duration ? 'Replay' : 'Play';
  ui['play-icon'].setAttribute('d', playing ? 'M4 2h3v12H4zM9 2h3v12H9z' : 'M4 2v12l10-6z');
  if (playing && !animation) animation = requestAnimationFrame(tick);
}

function tick(now) {
  animation = 0;
  if (!playing) return;
  if (lastTick !== null) time = Math.min(duration, time + (now - lastTick) * rate / 1000);
  lastTick = now;
  update();
  if (time >= duration) setPlaying(false);
  else animation = requestAnimationFrame(tick);
}

async function selectRun(run) {
  const token = ++request;
  setPlaying(false);
  playbackControls.forEach(control => { control.disabled = true; });
  ui.notice.textContent = 'Loading seed ' + run.seed + '…';
  ui.notice.hidden = false;
  try {
    if (!runs.has(run.seed)) runs.set(run.seed, await json(dataUrl(run.file)));
    if (token !== request) return;
    replay = runs.get(run.seed);
    time = Math.min(duration * .25, 15);
    const {control, ppo} = replay.meanQueue;
    for (const [key, value] of Object.entries(replay.meanQueue)) {
      ui[key + '-mean'].textContent = value.toFixed(2);
    }
    const difference = ppo - control;
    const gap = control ? (100 * Math.abs(difference) / control).toFixed(1) + '%' : Math.abs(difference).toFixed(2) + ' vehicles';
    ui.result.textContent = difference === 0
      ? 'Both controllers averaged the same number of stopped vehicles in this run.'
      : 'PPO averaged ' + gap + ' ' + (difference < 0 ? 'fewer' : 'more') + ' stopped vehicles in this run.';
    const columns = new Set(manifest.intersections.map(point => point[0])).size;
    const rows = new Set(manifest.intersections.map(point => point[1])).size;
    ui['scenario-meta'].textContent = columns + ' × ' + rows + ' grid · ' + Math.round(duration) + 's replay · Seed ' + run.seed
      + (run.seed === manifest.evaluationSeed ? ' (original eval seed)' : '');
    ui.notice.hidden = true;
    playbackControls.forEach(control => { control.disabled = false; });
    setPlaying(false);
    update();
  } catch (error) {
    if (token !== request) return;
    console.error(error);
    ui.notice.textContent = 'This replay could not be loaded. Select another traffic seed or refresh.';
  }
}

ui.play.addEventListener('click', () => {
  if (!playing && time >= duration) time = 0;
  setPlaying(!playing);
  update();
});
ui.restart.addEventListener('click', () => {
  time = 0;
  setPlaying(playing);
  update();
});
ui.speed.addEventListener('change', () => { rate = Number(ui.speed.value); });
ui.playhead.addEventListener('input', () => {
  time = Number(ui.playhead.value);
  if (time >= duration) setPlaying(false);
  else if (!playing) setPlaying(false);
  update();
});
ui.seed.addEventListener('change', () => {
  const run = manifest.runs.find(item => item.seed === Number(ui.seed.value));
  if (run) selectRun(run);
});
document.addEventListener('visibilitychange', () => { lastTick = null; });

async function showBenchmark() {
  try {
    const benchmark = await json(dataUrl('benchmark.json'));
    if (benchmark.candidateSha !== manifest.checkpointSha) return;
    const { runs, reductionVsControl, winsAgainstControl, pairedBootstrap95 } = benchmark;
    const outcome = reductionVsControl >= 0 ? 'fewer' : 'more';
    ui['benchmark-summary'].textContent = 'Directional PPO averaged ' + Math.abs(reductionVsControl).toFixed(1)
      + '% ' + outcome + ' stopped vehicles and beat Control on ' + winsAgainstControl + ' of ' + runs.length + ' traffic seeds.';
    const rows = [
      ['Control', benchmark.means.control],
      ['Original PPO', benchmark.means.legacy],
      ['Directional PPO', benchmark.means.directional],
    ];
    for (const [label, stats] of rows) {
      const row = ui['benchmark-rows'].insertRow();
      const heading = document.createElement('th');
      heading.scope = 'row';
      heading.textContent = label;
      row.append(heading);
      row.insertCell().textContent = stats.meanStopped.toFixed(2);
      row.insertCell().textContent = stats.meanExited.toFixed(1);
    }
    ui['benchmark-interval'].textContent = runs.length + ' paired ' + benchmark.secondsPerRun
      + 's runs in the same simulator. 95% bootstrap interval for reduction vs. Control: '
      + pairedBootstrap95.map(value => value.toFixed(1) + '%').join(' to ') + '.';
    ui.benchmark.hidden = false;
  } catch (error) {
    console.warn('Held-out benchmark unavailable', error);
  }
}

const charts = [ui['control-map'], ui['ppo-map'], ui['queue-chart']];
const resize = new ResizeObserver(entries => {
  for (const entry of entries) surface(entry.target);
  update();
});
charts.forEach(canvas => resize.observe(canvas));

try {
  manifest = await json(dataUrl('manifest.json'));
  duration = manifest.steps * manifest.dt;
  map = staticMap(manifest);
  ui.playhead.max = duration;
  ui.duration.textContent = formatTime(duration);
  for (const run of manifest.runs) ui.seed.add(new Option(run.seed, run.seed));
  ui.seed.disabled = false;
  const directional = manifest.profile === 'directional-v1';
  ui['ppo-description'].textContent = directional ? 'Direction-aware learned policy' : 'Original learned policy';
  ui.checkpoint.textContent = 'Checkpoint: ' + manifest.checkpoint + ' (' + manifest.checkpointSha.slice(0, 12) + '). '
    + (directional ? 'The policy also sees stopped and approaching vehicles by direction and the phase age. It was initialized from a directional signal rule and then fine-tuned with PPO. ' : '')
    + 'The available replays are separate from the held-out benchmark.';
  await selectRun(manifest.runs[0]);
  if (directional) showBenchmark();
} catch (error) {
  console.error(error);
  ui['scenario-meta'].textContent = 'Replay unavailable';
  ui.notice.textContent = 'The replay data could not be loaded. Serve the web folder over HTTP, including its data folder.';
  ui.notice.hidden = false;
}
