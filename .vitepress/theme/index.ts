import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import { defineAsyncComponent } from 'vue'
import './style.css'

const components = import.meta.glob('./components/*.vue')
export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    for (const [path, load] of Object.entries(components)) {
      app.component(path.split('/').pop()!.slice(0, -4), defineAsyncComponent(load as any))
    }
  }
} satisfies Theme
