(() => {
  const root = document.documentElement;
  const system = matchMedia('(prefers-color-scheme: dark)');
  let choice;
  try { choice = localStorage.getItem('paper-theme'); } catch { /* Offline file */ }
  function apply() {
    root.classList.toggle('dark', choice ? choice === 'dark' : system.matches);
    document.querySelector('.theme')?.setAttribute('aria-pressed', root.classList.contains('dark'));
  }
  apply();
  system.addEventListener('change', apply);
  document.addEventListener('DOMContentLoaded', () => {
    const button = document.querySelector('.theme');
    button.hidden = false;
    button.setAttribute('aria-pressed', root.classList.contains('dark'));
    button.onclick = () => {
      choice = root.classList.contains('dark') ? 'light' : 'dark';
      try { localStorage.setItem('paper-theme', choice); } catch { /* Offline file */ }
      apply();
    };
  });
})();
