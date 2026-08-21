(() => {
  const menu = document.querySelector('.menu-button');
  if (menu) {
    menu.addEventListener('click', () => document.body.classList.toggle('nav-open'));
  }
  document.querySelectorAll('.sidebar a').forEach((link) => {
    link.addEventListener('click', () => document.body.classList.remove('nav-open'));
  });
  document.querySelectorAll('pre').forEach((block) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'copy-button';
    button.textContent = 'Copy';
    button.addEventListener('click', async () => {
      const text = block.innerText.replace(/^Copy\s*/, '');
      try {
        await navigator.clipboard.writeText(text);
        button.textContent = 'Copied';
        setTimeout(() => { button.textContent = 'Copy'; }, 1200);
      } catch (_error) {
        button.textContent = 'Select text';
      }
    });
    block.appendChild(button);
  });
  document.querySelectorAll('[data-table-filter]').forEach((input) => {
    const target = document.getElementById(input.dataset.tableFilter);
    if (!target) return;
    input.addEventListener('input', () => {
      const query = input.value.trim().toLowerCase();
      target.querySelectorAll('tbody tr').forEach((row) => {
        row.hidden = query && !row.textContent.toLowerCase().includes(query);
      });
      target.querySelectorAll('details').forEach((group) => {
        const visible = [...group.querySelectorAll('tbody tr')].some((row) => !row.hidden);
        group.hidden = !visible;
        if (query && visible) group.open = true;
      });
    });
  });
})();
