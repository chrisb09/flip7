(() => {
  const root = document.documentElement;
  const system = matchMedia('(prefers-color-scheme: dark)');
  function preference(key, options, fallback) {
    try {
      const saved = document.cookie.split('; ').find(s => s.startsWith(`cfb_ui_${key}=`))?.split('=')[1]
        || localStorage.getItem(`paper-${key}`);
      if (options.includes(saved)) return saved;
    } catch { /* Storage may be disabled for offline files. */ }
    return fallback;
  }
  function save(key, value) {
    try {
      if (location.hostname === 'paper.christian-f-brinkmann.de') {
        document.cookie = `cfb_ui_${key}=${value}; Domain=christian-f-brinkmann.de; Path=/; Max-Age=31536000; SameSite=Lax; Secure`;
      }
      localStorage.setItem(`paper-${key}`, value);
    } catch { /* In-memory selection still works. */ }
  }
  let choice = preference('theme', ['light', 'dark', 'system'], 'system');
  function applyTheme() {
    root.classList.toggle('dark', choice === 'dark' || (choice === 'system' && system.matches));
  }
  applyTheme();
  system.addEventListener('change', applyTheme);
  document.addEventListener('DOMContentLoaded', () => {
    const nav = document.querySelector('.cfb-nav');
    const language = nav.querySelector('.cfb-language select');
    const theme = nav.querySelector('.cfb-theme select');
    const translations = Array.from(document.querySelectorAll('[data-de]'), el => [el, el.textContent]);
    function applyLanguage() {
      const de = language.value === 'de';
      if (document.querySelector('h1[data-de]')) root.lang = language.value;
      nav.lang = language.value;
      nav.setAttribute('aria-label', de ? 'Hauptnavigation' : 'Main navigation');
      language.setAttribute('aria-label', de ? 'Sprache' : 'Language');
      theme.setAttribute('aria-label', de ? 'Darstellung' : 'Appearance');
      for (const [el, en] of translations) {
        el.textContent = de ? el.dataset.de : en;
        el.lang = language.value;
      }
    }
    language.value = preference('lang', ['de', 'en'], /^de\b/i.test(navigator.language) ? 'de' : 'en');
    theme.value = choice;
    applyLanguage();
    language.onchange = () => { save('lang', language.value); applyLanguage(); };
    theme.onchange = () => { choice = theme.value; save('theme', choice); applyTheme(); };
    nav.querySelector('.cfb-settings').hidden = false;
  });
})();
