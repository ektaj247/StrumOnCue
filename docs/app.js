// The player at the top of the page: recorded simulation clips, picked by song, chord or strum pattern.
const VERSIONS = {
  planned: { label: 'Planned motions', text: 'Both hands follow planned motions (the scripted player).' },
  both: { label: 'Both hands learned', text: 'Both hands learned (planned pose or stroke plus learned corrections), trained separately and never on this song. An excerpt.' },
  residual: { label: 'Learned fretting', text: 'Fretting hand learned (planned pose plus learned corrections); strumming planned. An excerpt.' },
  v2: { label: 'First learned fretting', text: 'Our first fretting hand, learned from scratch; strumming planned. It gets some chords wrong. An excerpt.' },
  scratch: { label: 'First strumming learned from scratch', text: 'Our first strumming hand learned from scratch: it found a reward loophole and skips the strokes. An excerpt.' },
};

const SONGS = [
  { id: 'riptide', title: 'Riptide', bpm: 160, chords: 'Am G C', versions: ['planned', 'both', 'residual', 'v2'] },
  { id: 'stand-by-me', title: 'Stand By Me', bpm: 118, chords: 'A F#m Dsus2 E', versions: ['planned', 'both', 'residual', 'v2'] },
  { id: 'viva-la-vida', title: 'Viva la Vida', bpm: 138, chords: 'C Dsus2 G Em', versions: ['planned', 'residual', 'v2'] },
  { id: 'fly-me-to-the-moon', title: 'Fly Me to the Moon', bpm: 120, chords: '12 chords', versions: ['planned', 'residual', 'v2', 'scratch'] },
  { id: 'cant-help-falling-in-love', title: "Can't Help Falling in Love", bpm: 67, chords: 'C G Em Am F', versions: ['planned'] },
];

const PATTERNS = [
  ['P1', 'D.D.D.D.'], ['P2', 'DUDUDUDU'], ['P3', 'D.DU.UDU'], ['P4', 'D.D..UDU'],
  ['P5', 'D.mD..m.'], ['P6', 'd.d.d.dd.d.dd.d.'], ['P7', 'D.dudu'], ['P8', 'D.......'],
];

const video = document.getElementById('video');
const caption = document.getElementById('caption');
const state = { tab: 'songs', song: SONGS[0], version: 'planned' };

function load(src, poster, text, play) {
  video.poster = poster;
  video.src = src;
  caption.textContent = text;
  if (play) video.play().catch(() => {});
}

function pressed(list, button) {
  list.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
}

function button(label, onClick) {
  const b = document.createElement('button');
  b.type = 'button';
  if (typeof label === 'string') b.textContent = label; else b.append(label);
  b.addEventListener('click', () => onClick(b));
  return b;
}

// Songs
const songList = document.getElementById('song-list');
const versionList = document.getElementById('version-list');
const versionHint = document.getElementById('version-hint');

function songSrc(song, version) {
  return version === 'planned' ? `media/songs/${song.id}` : `media/learned/${song.id}-${version}`;
}

function showSong(play) {
  const { song, version } = state;
  const key = songSrc(song, version);
  const name = key.split('/').pop();
  load(`${key}.mp4`, `media/posters/${name}.jpg`,
    `${song.title} · ${song.bpm} beats per minute · ${song.chords}. ${VERSIONS[version].text}`, play);
  versionHint.textContent = VERSIONS[version].text;
}

function renderVersions() {
  versionList.replaceChildren();
  Object.entries(VERSIONS).forEach(([key, v]) => {
    if (!state.song.versions.includes(key)) return;
    const b = button(v.label, el => { state.version = key; pressed(versionList, el); showSong(true); });
    b.setAttribute('aria-pressed', String(key === state.version));
    versionList.append(b);
  });
}

SONGS.forEach(song => {
  const b = button(song.title, el => {
    state.song = song;
    if (!song.versions.includes(state.version)) state.version = 'planned';
    pressed(songList, el);
    renderVersions();
    showSong(true);
  });
  b.setAttribute('aria-pressed', String(song === state.song));
  songList.append(b);
});
renderVersions();

// Chords
const chordList = document.getElementById('chord-list');
const NO_CLIP = new Set(['chord-Gsus2', 'chord-Dsus2barre']);
const STRINGS = ['G', 'C', 'E', 'A'];
const LETTER = { index: 'I', middle: 'M', ring: 'R', little: 'L' };

function diagram(chord) {
  const svg = document.getElementById('diagram');
  const x = s => 30 + s * 30, y = f => 34 + (f - .5) * 34;
  let g = '';
  for (let f = 0; f <= 4; f++) g += `<line x1="30" x2="120" y1="${34 + f * 34}" y2="${34 + f * 34}" stroke="${f ? '#CFC4BC' : '#1E1B1D'}" stroke-width="${f ? 1.5 : 5}"/>`;
  STRINGS.forEach((s, i) => {
    g += `<line x1="${x(i)}" x2="${x(i)}" y1="34" y2="170" stroke="#4A4246" stroke-width="1.5"/>`;
    g += `<text x="${x(i)}" y="16" text-anchor="middle" font-size="12" fill="#776D72" font-family="Inter, Arial">${s}</text>`;
    if (chord.frets[i] === 0) g += `<circle cx="${x(i)}" cy="26" r="4" fill="none" stroke="#4A4246" stroke-width="1.5"/>`;
  });
  const barre = chord.fingers.match(/(\w+) barre ([GCEA]+)(\d)/);
  if (barre) {
    const ss = [...barre[2]].map(s => STRINGS.indexOf(s)), f = +barre[3];
    g += `<rect x="${x(Math.min(...ss)) - 11}" y="${y(f) - 11}" width="${x(Math.max(...ss)) - x(Math.min(...ss)) + 22}" height="22" rx="11" fill="#8A1E2C"/>`;
    g += `<text x="${(x(Math.min(...ss)) + x(Math.max(...ss))) / 2}" y="${y(f) + 5}" text-anchor="middle" font-size="13" font-weight="700" fill="#F6F2EC" font-family="Inter, Arial">${LETTER[barre[1]]}</text>`;
  }
  for (const m of chord.fingers.matchAll(/(index|middle|ring|little) ([GCEA])(\d)/g)) {
    const i = STRINGS.indexOf(m[2]), f = +m[3];
    g += `<circle cx="${x(i)}" cy="${y(f)}" r="11" fill="#8A1E2C"/>`;
    g += `<text x="${x(i)}" y="${y(f) + 5}" text-anchor="middle" font-size="13" font-weight="700" fill="#F6F2EC" font-family="Inter, Arial">${LETTER[m[1]]}</text>`;
  }
  svg.innerHTML = g;
  svg.setAttribute('aria-label', `${chord.name}: ${chord.fingers}`);
}

function showChord(chord, play) {
  document.getElementById('chord-name').textContent = chord.name;
  document.getElementById('chord-frets').textContent = `Frets on G C E A: ${chord.frets.join(' ')}`;
  document.getElementById('chord-fingers').textContent = chord.fingers === 'all open' ? 'No finger presses: all strings open.' : `Fingers: ${chord.fingers}.`;
  diagram(chord);
  if (NO_CLIP.has(chord.file)) {
    video.pause();
    video.removeAttribute('src');
    video.removeAttribute('poster');
    video.load();
    caption.textContent = `${chord.name} holds in the chord table, but it was calibrated with planner settings the song player does not use yet, so there is no clip of it.`;
    return;
  }
  load(`media/clips/${chord.file}.mp4`, `media/posters/${chord.file}.jpg`,
    `${chord.name}, held by the fretting hand and strummed eight times at 90 beats per minute (planned motions). I index, M middle, R ring, L little finger.`, play);
}

CHORDS.forEach((chord, k) => {
  const b = button(chord.name, el => { pressed(chordList, el); showChord(chord, true); });
  b.setAttribute('aria-pressed', String(k === 0));
  chordList.append(b);
});

// Strum patterns
const patternList = document.getElementById('pattern-list');

function slots(pattern) {
  const wrap = document.createElement('span');
  wrap.className = 'slots';
  for (const c of pattern) {
    const s = document.createElement('span');
    s.textContent = c === '.' ? '' : c;
    if (c !== '.') s.className = 'on';
    wrap.append(s);
  }
  return wrap;
}

PATTERNS.forEach(([id, pattern], k) => {
  const label = document.createElement('span');
  label.append(Object.assign(document.createElement('b'), { textContent: id }), slots(pattern));
  label.style.display = 'inline-flex';
  label.style.gap = '10px';
  label.style.alignItems = 'center';
  const b = button(label, el => {
    pressed(patternList, el);
    load(`media/clips/pattern-${id}.mp4`, `media/posters/pattern-${id}.jpg`,
      `Strum pattern ${id} (${pattern}) on a C chord at 90 beats per minute, planned motions; ${pattern.length === 6 ? 'three' : 'four'} beats per bar.`, true);
  });
  b.setAttribute('aria-pressed', String(k === 0));
  patternList.append(b);
});

// Tabs
document.querySelectorAll('.tabs button').forEach(tab => tab.addEventListener('click', () => {
  document.querySelectorAll('.tabs button').forEach(t => t.setAttribute('aria-selected', String(t === tab)));
  document.querySelectorAll('.panel').forEach(p => { p.hidden = p.dataset.panel !== tab.dataset.tab; });
  video.pause();
  if (tab.dataset.tab === 'songs') showSong(false);
  if (tab.dataset.tab === 'chords') showChord(CHORDS[[...chordList.children].findIndex(b => b.getAttribute('aria-pressed') === 'true')] || CHORDS[0], false);
  if (tab.dataset.tab === 'patterns') patternList.querySelector('[aria-pressed="true"]').click();
}));

showSong(false);

// Open a tab from the address, e.g. .../#chords
const start = document.querySelector(`.tabs button[data-tab="${location.hash.slice(1)}"]`);
if (start) start.click();
