'use strict';

const one = selector => document.querySelector(selector);
const all = selector => document.querySelectorAll(selector);

// GitHub project pages can use any owner or repository name.
const host = location.hostname.match(/^([A-Za-z0-9-]+)\.github\.io$/);
if (host) {
  const name = location.pathname.split('/').filter(Boolean)[0];
  const repo = name && name !== 'index.html' ? name : location.hostname;
  const url = 'https://github.com/' + host[1] + '/' + encodeURIComponent(repo);
  one('[data-repo]').href = url;
  one('[data-readme]').href = url + '#quickstart';
} else if (location.protocol === 'file:') {
  one('[data-readme]').href = '../README.md#quickstart';
}

function select(group, update) {
  const buttons = all(group);
  for (const button of buttons) {
    button.addEventListener('click', () => {
      for (const item of buttons) item.setAttribute('aria-pressed', String(item === button));
      update(button);
    });
  }
}

select('[data-case]', button => {
  const missed = button.dataset.case === 'partial';
  one('.demo').classList.toggle('partial', missed);
  one('#case-story').textContent = missed
    ? 'The agent reviews four playlists on the first page and misses the last two.'
    : 'The agent checks the next page and reviews all six eligible playlists.';
  one('#outcome').textContent = missed ? '−0.75' : '+0.25';
  one('#credit').textContent = missed ? '−0.58' : '+0.32';
  one('#case-note').textContent = missed
    ? 'The task fails. The reviews it did submit were valid, so those actions receive a smaller penalty than the trajectory average.'
    : 'Six of eight rollouts succeed. In this successful rollout, the review action receives more credit than the trajectory average.';
});

// Rows follow Tables 3 and 1. Columns are avg@4 and best@4, in percent.
const results = {
  aw9: [[55.21, 80.95], [75.15, 91.67], [80.36, 92.26]],
  bf4: [[42.75, 61.50], [49.75, 70.25], [57.13, 74.00]],
};
const setting = one('#setting');
const appNote = one('#setting-note').textContent;
function draw() {
  const metric = one('[data-metric][aria-pressed="true"]');
  const name = setting.selectedOptions[0].textContent;
  const description = name + ', ' + metric.textContent;
  one('#caption').textContent = description;
  const scores = results[setting.value];
  all('.chart tbody tr').forEach((row, i) => {
    const value = scores[i][metric.dataset.metric].toFixed(2) + '%';
    row.querySelector('.number').textContent = value;
    row.querySelector('i').style.setProperty('--v', value);
  });
  const note = setting.value === 'aw9' ? appNote
    : 'Table 1 · Official BFCL multi-turn, 800 instances. The training code here targets AppWorld.';
  one('#setting-note').textContent = note;
  one('#setting-note').setAttribute('aria-label', description + '. ' + note);
}
select('[data-metric]', draw);
setting.addEventListener('change', draw);
draw();

// The links open the full-resolution images when native dialogs are unavailable.
const viewer = one('#figure-viewer');
if (typeof viewer.showModal === 'function') {
  const pane = one('.viewer-image');
  const image = pane.querySelector('img');
  const zoom = one('[data-zoom]');

  function setZoom(enlarged, x = 0, y = 0) {
    pane.classList.toggle('zoomed', enlarged);
    zoom.textContent = enlarged ? 'Fit to screen' : 'Zoom in';
    pane.scrollTo(x * image.clientWidth - pane.clientWidth / 2,
                  y * image.clientHeight - pane.clientHeight / 2);
  }

  function zoomAt(event, target) {
    const box = target.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width;
    const y = (event.clientY - box.top) / box.height;
    if (x >= 0 && x <= 1 && y >= 0 && y <= 1) setZoom(true, x, y);
    else setZoom(true);
  }

  for (const link of all('.enlarge')) {
    link.setAttribute('aria-haspopup', 'dialog');
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const figure = link.closest('figure');
      const source = figure.querySelector('img');
      one('#viewer-title').textContent = figure.querySelector('.figure-index').textContent
        + ' · ' + figure.querySelector('h3').textContent;
      image.src = link.href;
      image.alt = source.alt;
      image.width = Number(source.getAttribute('width'));
      image.height = Number(source.getAttribute('height'));
      viewer.showModal();
      // A phone tap opens the selected detail directly.
      if (window.matchMedia('(max-width: 720px)').matches) zoomAt(event, source);
      else setZoom(false);
    });
  }

  zoom.addEventListener('click', () => setZoom(!pane.classList.contains('zoomed')));
  image.addEventListener('click', event => {
    if (pane.classList.contains('zoomed')) setZoom(false);
    else zoomAt(event, image);
  });
  one('[data-close]').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => {
    if (event.target === viewer) viewer.close();
  });
}

for (const button of all('[data-copy]')) {
  const label = button.querySelector('span');
  label.setAttribute('aria-live', 'polite');
  button.addEventListener('click', async () => {
    const target = document.getElementById(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(target.textContent);
      label.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(target);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      label.textContent = document.execCommand('copy') ? 'Copied' : 'Select and copy';
    }
    setTimeout(() => { label.textContent = 'Copy'; }, 2100);
  });
}
