<script lang="ts">
  import { fetchGarments } from '../lib/api';
  import type { Garment } from '../lib/types';
  import GarmentGrid from '../lib/components/GarmentGrid.svelte';
  import GarmentUploader from '../lib/components/GarmentUploader.svelte';
  import StylistChat from '../lib/components/StylistChat.svelte';
  import FittingMirror from '../lib/components/FittingMirror.svelte';
  import ThemeToggle from '../lib/components/ThemeToggle.svelte';

  let garments: Garment[] = $state([]);
  let selectedGarmentId: string | null = $state(null);
  let searchQuery = $state('');
  let tab: 'wardrobe' | 'stylist' = $state('wardrobe');
  let searchTimer: ReturnType<typeof setTimeout>;

  async function refresh(query = '') {
    try {
      garments = await fetchGarments(query);
    } catch (err) {
      console.error('Failed to fetch garments', err);
    }
  }

  $effect(() => {
    const q = searchQuery;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => refresh(q), 500);
    return () => clearTimeout(searchTimer);
  });

  function selectFromStylist(id: string) {
    selectedGarmentId = id;
  }
</script>

<svelte:head>
  <title>The Atelier</title>
</svelte:head>

<div class="atelier">
  <header class="masthead">
    <div class="wordmark">
      <span class="wordmark-mark">✦</span>
      <div>
        <h1 class="display">The Atelier</h1>
        <p class="tagline">Personal styling &amp; fitting, from your own wardrobe</p>
      </div>
    </div>
    <nav class="tabs">
      <button class:active={tab === 'wardrobe'} onclick={() => (tab = 'wardrobe')}>Wardrobe</button>
      <button class:active={tab === 'stylist'} onclick={() => (tab = 'stylist')}>Your Stylist</button>
      <ThemeToggle />
    </nav>
  </header>

  <hr class="hr-brass" />

  <main class="floor">
    <section class="left-pane">
      {#if tab === 'wardrobe'}
        <div class="search-row">
          <input type="search" placeholder="Search the wardrobe…" bind:value={searchQuery} />
        </div>
        <div class="uploader-slot">
          <GarmentUploader onUploadComplete={() => refresh(searchQuery)} />
        </div>
        <GarmentGrid {garments} selectedId={selectedGarmentId} onSelect={(id) => (selectedGarmentId = id)} />
      {:else}
        <StylistChat onSelectGarment={selectFromStylist} />
      {/if}
    </section>

    <aside class="right-pane">
      <FittingMirror {selectedGarmentId} />
    </aside>
  </main>
</div>

<style>
  .atelier {
    max-width: 1400px;
    margin: 0 auto;
    padding: var(--space-8) var(--space-6) var(--space-24);
  }

  .masthead {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: var(--space-6);
    padding-bottom: var(--space-6);
  }

  .wordmark {
    display: flex;
    align-items: center;
    gap: var(--space-3);
  }

  .wordmark-mark {
    font-size: 1.5rem;
    color: var(--color-brass);
  }

  .wordmark h1 {
    font-size: var(--text-display-md);
  }

  .tagline {
    margin: 0;
    font-size: var(--text-sm);
    color: var(--color-ink-soft);
  }

  .tabs {
    display: flex;
    align-items: center;
    gap: var(--space-6);
  }

  .tabs button {
    background: none;
    border: none;
    padding: var(--space-2) 0;
    font-family: var(--font-body);
    font-size: var(--text-label);
    font-weight: 500;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--color-ink-faint);
    border-bottom: 1px solid transparent;
    transition: color 200ms var(--ease-atelier), border-color 200ms var(--ease-atelier);
  }

  .tabs button:hover {
    color: var(--color-ink);
  }

  .tabs button.active {
    color: var(--color-accent);
    border-bottom-color: var(--color-accent);
  }

  .floor {
    display: grid;
    grid-template-columns: 1fr;
    gap: var(--space-12);
    padding-top: var(--space-8);
  }

  @media (min-width: 960px) {
    .floor {
      grid-template-columns: 1.4fr 1fr;
      align-items: start;
    }
  }

  .left-pane {
    display: flex;
    flex-direction: column;
    gap: var(--space-6);
    min-height: 32rem;
  }

  .search-row input {
    width: 100%;
    font-family: var(--font-display);
    font-style: italic;
    font-size: var(--text-lg);
    color: var(--color-ink);
    background: transparent;
    border: none;
    border-bottom: 1px solid var(--color-border-strong);
    padding: var(--space-2) 0;
  }

  .search-row input:focus {
    outline: none;
    border-bottom-color: var(--color-accent);
  }

  .search-row input::placeholder {
    color: var(--color-ink-faint);
  }

  .uploader-slot {
    max-width: 20rem;
  }

  .right-pane {
    position: sticky;
    top: var(--space-8);
  }
</style>
