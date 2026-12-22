import { defineConfig } from 'vitepress'
import { renderMermaidSVG } from 'beautiful-mermaid'
import { chapters, appendix } from './catalog'
import { existsSync, readdirSync } from 'node:fs'
import { base, dist, pages, repository, shared } from '../deploy/site.mjs'

// Independent repositories inside the workspace have their own documentation.
const nestedRepos = readdirSync('.', { withFileTypes: true })
  .filter(d => d.isDirectory() && existsSync(d.name + '/.git'))
  .map(d => d.name + '/**')

// The CML file viewer needs a filename even for the homepage. VitePress
// normalizes index.html to a directory, so use a named page for this build.
const home = shared ? '/home.html' : '/'

const groups = chapters.map(({ title, short, dir, pages }, i) => ({
  text: '第 ' + i + ' 章 · ' + (short || title),
  collapsed: i > 0,
  items: pages.map(([slug, label]) => ({
    text: label, link: '/chapters/' + dir + '/' + slug
  }))
}))

export default defineConfig({
  base,
  outDir: dist,
  ...(shared ? {
    rewrites: { 'index.md': 'home.md' },
    locales: { root: { label: '简体中文', link: home } }
  } : {}),
  lang: 'zh-CN',
  title: '训练动力学',
  description: '从单个 token 的梯度到大模型的计算最优分配，用推导、交互图和 PyTorch 实验理解 LLM 训练。',
  head: [['link', { rel: 'icon', href: base + 'mark.svg' }]],
  srcExclude: ['README.md', 'REVIEW.md', '.venv/**', 'tests/**', 'deploy/**', ...nestedRepos],
  markdown: {
    math: true,
    config(md) {
      const fence = md.renderer.rules.fence!
      md.renderer.rules.fence = (tokens, i, options, env, self) => {
        if (tokens[i].info.trim() !== 'mermaid') return fence(tokens, i, options, env, self)
        // Render local Mermaid fences at build time. Shared theme CSS keeps fonts offline.
        const svg = renderMermaidSVG(tokens[i].content.trim(), {
          bg: 'var(--vp-c-bg-alt)', fg: 'var(--vp-c-text-1)',
          accent: 'var(--vp-c-brand-1)', transparent: true, padding: 12
        })
          .replace(/<style>[\s\S]*?<\/style>/g, '')
          .replace(/arrowhead/g, 'flow-' + i + '-arrowhead')
        const wide = /^(flowchart|graph) (LR|RL)/.test(tokens[i].content.trim())
        return '<figure class="flowchart' + (wide ? ' wide' : '') + '" tabindex="0">' + svg + '</figure>\n'
      }
    }
  },
  themeConfig: {
    logo: '/mark.svg',
    ...(pages ? { socialLinks: [{ icon: 'github' as const, link: repository }] } : {}),
    nav: [
      { text: '首页', link: home },
      { text: '章节', activeMatch: '^/chapters/', items: groups.map(g => ({text:g.text,link:g.items[0].link})) },
      { text: '综合实验', link: '/lab' },
      { text: '查阅指南', link: '/guide' }
    ],
    sidebar: [...groups, {text: '附录', items: appendix}],
    outline: { level: [2, 3], label: '本页目录' },
    docFooter: {prev: '上一篇', next: '下一篇'},
    sidebarMenuLabel: '章节目录', returnToTopLabel: '返回顶部',
    darkModeSwitchLabel: '外观', lightModeSwitchTitle: '切换浅色', darkModeSwitchTitle: '切换深色',
    search: {
      provider: 'local',
      options: {
        miniSearch: {
          options: {
            tokenize: (s: string) => s.toLowerCase().match(/[\p{Script=Han}]|[\p{Script=Latin}0-9μ]+/gu) || []
          }
        },
        translations: {
          button: {buttonText:'搜索',buttonAriaLabel:'搜索文章'},
          modal: {displayDetails:'显示详情',resetButtonTitle:'清空',backButtonTitle:'返回',noResultsText:'没有找到相关内容',footer:{selectText:'选择',navigateText:'切换',closeText:'关闭'}}
        }
      }
    }
  }
})
