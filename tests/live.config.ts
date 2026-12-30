import {defineConfig} from '@playwright/test'
// This optional check sends only synthetic, unsaved audio to the local instance.
export default defineConfig({
 testDir:'.',
 testMatch:'app.spec.ts',
 grep:/separate uploads render/,
 outputDir:'../data/live-results',
 use:{baseURL:'http://127.0.0.1:8000',actionTimeout:10000},
 timeout:35000
})
