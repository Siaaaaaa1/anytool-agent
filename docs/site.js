'use strict';

const one = selector => document.querySelector(selector);
const all = selector => document.querySelectorAll(selector);

const chinese = document.documentElement.lang === 'zh-CN';
const language = one('[data-language]');
const local = location.protocol === 'file:';
if (!local) language.href = chinese ? '../' : 'zh/';

function syncLanguageLink() {
  language.hash = location.hash;
}
syncLanguageLink();
window.addEventListener('hashchange', syncLanguageLink);

// Resolve the project root on both language routes, including forks.
const host = location.hostname.match(/^([A-Za-z0-9-]+)\.github\.io$/);
if (host) {
  const project = location.pathname.split('/').filter(Boolean)[0];
  const repo = !project || project === 'index.html' || project === 'zh' ? location.hostname : project;
  const url = 'https://github.com/' + host[1] + '/' + encodeURIComponent(repo);
  const readme = one('[data-readme]');
  readme.href = readme.href.replace(one('[data-repo]').href, url);
  one('[data-repo]').href = url;
} else if (local) {
  one('[data-readme]').href = chinese ? '../../README.zh-CN.md' : '../README.md#quickstart';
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

// The records are fictional. Both contacts have the same display name.
const requests = [...all('.bills li')];
const pending = requests.filter(item => item.dataset.status === 'pending' && item.dataset.month === '5');
const coworker = one('[data-coworker]');
const coworkerEmail = coworker.querySelector('small').textContent;
const names = new Map([...all('[data-contact]')].map(contact =>
  [contact.querySelector('small').textContent, contact.querySelector('strong').textContent]
));
const expected = pending.filter(item => item.dataset.email === coworkerEmail);
const reminder = one('#reminders li').cloneNode(true);
const check = one('.match svg').cloneNode(true);

function cents(items) {
  return items.reduce((sum, item) => sum + Number(item.dataset.cents), 0);
}

function simulate(strategy) {
  const byName = strategy === 'name';
  const merge = strategy === 'merge';
  const matches = byName
    ? pending.filter(item => names.get(item.dataset.email) === names.get(coworkerEmail))
    : expected;
  const entries = merge ? [matches] : matches.map(item => [item]);
  one('.example').dataset.strategy = strategy;

  for (const item of requests) {
    const matched = matches.includes(item);
    item.classList.toggle('included', matched);
    item.classList.toggle('mistake', matched && !expected.includes(item));
    item.querySelector('.match').replaceChildren(matched ? check.cloneNode(true) : '–');
  }

  const count = one('[data-count]');
  count.textContent = entries.length + ' ' + (entries.length === 1 ? count.dataset.one : count.dataset.many);
  const total = cents(matches);
  one('[data-total]').textContent = '$' + (total / 100).toFixed(2);

  const tasks = entries.map(group => {
    const cost = cents(group);
    const task = reminder.cloneNode(true);
    task.querySelector('.cost').textContent = '$' + (cost / 100).toFixed(2);
    task.classList.toggle('mistake', group.length !== 1 || !expected.includes(group[0]));
    return task;
  });
  one('#reminders').replaceChildren(...tasks);
  const passed = entries.length === expected.length &&
    expected.every(item => entries.some(group => group.length === 1 && group[0] === item));
  one('[data-pass]').hidden = !passed;
  one('[data-fail]').hidden = passed;
  one('#reward').textContent = passed ? 'R = 1' : 'R = 0';
  for (const story of all('[data-story]')) story.hidden = story.dataset.story !== strategy;
}
select('[data-case]', button => simulate(button.dataset.case));

// Both plots read their values from the corresponding AppWorld table cells.
select('[data-metric]', button => {
  for (const cell of all('.chart .number')) {
    const value = cell.dataset[button.dataset.metric] + '%';
    cell.textContent = value;
    cell.closest('tr').querySelector('.track i').style.setProperty('--v', value);
  }
  for (const caption of all('[data-caption]')) caption.textContent = button.textContent;
});

// The links open the full-resolution images when native dialogs are unavailable.
const viewer = one('#figure-viewer');
if (typeof viewer.showModal === 'function') {
  const pane = one('.viewer-image');
  const image = pane.querySelector('img');
  const zoom = one('[data-zoom]');
  const zoomLabel = zoom.textContent;

  function setZoom(enlarged, x = 0, y = 0) {
    pane.classList.toggle('zoomed', enlarged);
    zoom.textContent = enlarged ? zoom.dataset.fit : zoomLabel;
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
  const original = label.textContent;
  label.setAttribute('aria-live', 'polite');
  button.addEventListener('click', async () => {
    const target = document.getElementById(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(target.textContent);
      label.textContent = button.dataset.copied;
    } catch {
      const range = document.createRange();
      range.selectNodeContents(target);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      label.textContent = document.execCommand('copy') ? button.dataset.copied : button.dataset.manual;
    }
    setTimeout(() => { label.textContent = original; }, 2100);
  });
}
