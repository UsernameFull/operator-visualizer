// Shared page chrome; Observable continues to own routing and reactivity.
export function workspaceHeader(active = 'operators', {sourceLicense, project} = {}) {
  const items = [
    ['operators', './', '算子演示'],
    ['profile', './profile.html', 'Profile'],
    ['notices', './third-party-notices.html', '第三方许可']
  ];
  const header = document.createElement('header');
  header.className = 'workspace-header';
  const brand = document.createElement('a');
  brand.className = 'workspace-brand';
  brand.href = './';
  brand.setAttribute('aria-label', project?.title ?? 'ASCEND · 算子可视化首页');
  brand.textContent = project?.title ?? 'ASCEND · 算子可视化';
  const nav = document.createElement('nav');
  nav.className = 'workspace-nav';
  nav.setAttribute('aria-label', '可视化工作区');
  for (const [key, href, text] of items) {
    if (project && key === 'profile') continue;
    const link = document.createElement('a');
    link.href = href;
    link.textContent = text;
    if (key === active) link.setAttribute('aria-current', 'page');
    nav.append(link);
  }
  if (sourceLicense) {
    const link = document.createElement('a');
    link.href = sourceLicense;
    link.textContent = 'FlashKDA 源码许可（MIT）';
    link.target = '_blank';
    link.rel = 'noopener';
    nav.append(link);
  }
  header.append(brand, nav);
  return header;
}
