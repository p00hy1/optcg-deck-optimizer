import fs from "node:fs";
import path from "node:path";

// Executed from inside the open-optcg repo via:
//   pnpm exec tsx <path>/export_compact_assets_nowasm.ts [outPath]
// Mirrors tools/export-compact-assets.ts without importing engine-core's WASM browser backend.
async function main(): Promise<void> {
  const repoRoot = process.cwd();
  const outPath = process.argv[2] ?? path.join(repoRoot, "dist", "compact-assets.json");

  const { bundleSourceHash } = await import(path.join(repoRoot, "tools/bundle-source-hash.ts"));
  const { cardRegistry } = await import(path.join(repoRoot, "packages/cards/src/index.ts"));
  const { deckManifests, SELECTABLE_DECK_IDS } = await import(
    path.join(repoRoot, "packages/decks/src/index.ts")
  );
  const {
    damageReplacementCards,
    donCountReaders,
    leaderWatcherCards,
    onOpponentAttackCards,
    selfWhenRestedCards,
  } = await import(path.join(repoRoot, "packages/engine-core/src/mechanics-meta.ts"));
  const { LEADER_PRIORS } = await import(
    path.join(repoRoot, "packages/agents/src/scorer/leader-priors.ts")
  );
  const {
    resolveTrainingDeck,
    trainingDeckDivision,
    TRAINING_DECK_IDS,
    TRAINING_DECK_VARIANTS,
  } = await import(path.join(repoRoot, "ml/bridge/decks.ts"));

  const priorCache = new Map<string, Map<string, number>>();
  function leaderPrior(leader: string): Map<string, number> {
    let prior = priorCache.get(leader);
    if (!prior) {
      prior = new Map<string, number>();
      const known = LEADER_PRIORS[leader];
      if (known) {
        for (const pair of known[1].split(" ")) {
          const [number, copies] = pair.split(":");
          if (number && copies) prior.set(number, Number(copies));
        }
      } else {
        const lists = Object.values(deckManifests).filter(
          (manifest: any) => manifest.leader === leader,
        );
        for (const list of lists as any[]) {
          for (const [number, count] of Object.entries(list.cards)) {
            prior.set(number, (prior.get(number) ?? 0) + (count as number) / lists.length);
          }
        }
      }
      priorCache.set(leader, prior);
    }
    return prior;
  }

  const cardNumbers = [...cardRegistry.keys()].sort();
  const cardRows: Record<string, number> = {};
  for (let i = 0; i < cardNumbers.length; i += 1) {
    cardRows[cardNumbers[i]!] = i;
  }

  const leaderSet = new Set<string>();
  for (const card of cardRegistry.values()) {
    if ((card as any).category === "leader") leaderSet.add((card as any).cardNumber);
  }
  for (const manifest of Object.values(deckManifests)) {
    leaderSet.add((manifest as any).leader);
  }

  const leaderPriors: Record<string, [string, number][]> = {};
  for (const leader of [...leaderSet].sort()) {
    const entries = [...leaderPrior(leader).entries()].sort(([a], [b]) =>
      a < b ? -1 : a > b ? 1 : 0,
    );
    if (entries.length > 0) leaderPriors[leader] = entries;
  }

  const allDeckIds = new Set<string>([
    ...SELECTABLE_DECK_IDS,
    ...TRAINING_DECK_IDS,
    ...(Object.values(TRAINING_DECK_VARIANTS).flat() as string[]),
  ]);

  const decks: Record<
    string,
    {
      leader: string;
      cards: string[];
      seedKey: string;
      counts: Record<string, number>;
    }
  > = {};
  for (const deckId of [...allDeckIds].sort()) {
    const resolved = resolveTrainingDeck(deckId);
    const counts: Record<string, number> = {};
    for (const cn of resolved.cards) counts[cn] = (counts[cn] ?? 0) + 1;
    decks[deckId] = {
      leader: resolved.leader,
      cards: [...resolved.cards],
      seedKey: resolved.seedKey ?? deckId,
      counts,
    };
  }

  const readers = donCountReaders();
  const payload = {
    compactVersion: 10,
    sourceHash: bundleSourceHash(),
    cardRows,
    leaderPriors,
    decks,
    trainingDeckIds: [...TRAINING_DECK_IDS],
    trainingDeckDivisions: Object.fromEntries(
      TRAINING_DECK_IDS.map((deck: string) => [deck, trainingDeckDivision(deck)]),
    ),
    trainingDeckVariants: TRAINING_DECK_VARIANTS,
    selectableDeckIds: [...SELECTABLE_DECK_IDS],
    dominance: {
      onOpponentAttackCards: [...onOpponentAttackCards()].sort(),
      leaderWatcherCards: [...leaderWatcherCards()].sort(),
      selfWhenRestedCards: [...selfWhenRestedCards()].sort(),
      damageReplacementCards: [...damageReplacementCards()].sort(),
      donCountReaders: {
        reactions: [...readers.reactions].sort(),
        ceilings: [...readers.ceilings].sort(),
        ramps: Object.fromEntries(
          [...readers.ramps.entries()].sort(([a], [b]) =>
            a < b ? -1 : a > b ? 1 : 0,
          ),
        ),
        opponent: [...readers.opponent].sort(),
      },
    },
  };

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, `${JSON.stringify(payload)}\n`);
  console.log(
    `Exported compact assets (no-wasm) -> ${outPath} (${cardNumbers.length} cards, ${Object.keys(leaderPriors).length} leaders, ${Object.keys(decks).length} decks, ${(fs.statSync(outPath).size / 1024).toFixed(0)} KiB)`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
