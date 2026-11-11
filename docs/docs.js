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
<<<<<<< HEAD
=======

  // Cross-page search uses a bundled index (no HTTP server required).
  const sidebar = document.querySelector('.sidebar nav');
  if (sidebar && Array.isArray(window.AIR_PARAMETERS)) {
    const root = document.createElement('div');
    root.className = 'air-global-search';
    const input = document.createElement('input');
    input.type = 'search';
    input.className = 'search-box';
    input.setAttribute('aria-label', 'Find any parameter');
    input.placeholder = 'Find a parameter…';
    const results = document.createElement('div');
    results.className = 'air-search-results';
    root.appendChild(input);
    root.appendChild(results);
    sidebar.insertBefore(root, sidebar.firstChild);
    const prefix = window.location.pathname.includes('/how_to/') ? '../' : '';
    input.addEventListener('input', () => {
      const query = input.value.toLowerCase().trim();
      results.replaceChildren();
      if (query.length < 2) return;
      window.AIR_PARAMETERS.filter(item => [item.path, item.title,
        item.description, item.default, item.range].join(' ').toLowerCase().includes(query))
        .slice(0, 20).forEach(item => {
          const link = document.createElement('a');
          link.href = prefix + item.href;
          link.textContent = item.path + ' · default: ' + item.default + (item.range ? ' · ' + item.range : '');
          link.title = item.description;
          results.appendChild(link);
        });
    });
  }

>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
})();
