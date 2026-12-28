import { mount } from 'svelte';
import './app.css';
import App from './App.svelte';
import AvatarStandalone from './AvatarStandalone.svelte';

const target = document.getElementById('app');
if (!target) throw new Error('missing #app mount point');

// `?avatar=1` (or `#avatar`) mounts the standalone avatar stage without the console layout.
const standalone =
  new URLSearchParams(window.location.search).get('avatar') === '1' ||
  window.location.hash === '#avatar';

export default mount(standalone ? AvatarStandalone : App, { target });
