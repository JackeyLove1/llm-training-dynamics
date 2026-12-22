import { readFileSync } from 'node:fs'

// Build and browser checks must agree about the URL prefix. A public checkout
// never needs an SSH configuration or access to the optional file viewer.
const read = path => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'))
export const pages = process.env.DOCS_TARGET === 'pages'
export const shared = process.env.CML_INTRANET === '1'
if (pages && shared) throw new Error('Choose one deployment target per build')

const metadata = read('../package.json')
const url = new URL(metadata.homepage)
export const repository = metadata.repository.url.replace(/^git\+|\.git$/g, '')
const intranet = shared ? read('./intranet.json') : null

export const base = pages ? url.pathname : shared ? '/view' + intranet.directory + '/' : '/'
export const dist = pages ? '.vitepress/dist-pages' : shared ? '.vitepress/dist-intranet' : '.vitepress/dist'
export const remoteOrigin = pages ? url.origin : intranet?.origin
export const homeFile = shared ? 'home.html' : 'index.html'
if (!base.endsWith('/')) throw new Error('Site base must end in a slash')
