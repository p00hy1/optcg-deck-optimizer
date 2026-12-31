import fs from "node:fs";
import path from "node:path";

// Executed from inside the open-optcg repo via:
//   pnpm exec tsx <path>/export_legality_catalog.ts <outPath>
async function main(): Promise<void> {
  const repoRoot = process.cwd();
  const outPath = process.argv[2] ?? path.join(repoRoot, "dist", "legality-catalog.json");

  const { cardFormatLegality, cardRegistry, cardFacts } = await import(
    path.join(repoRoot, "packages/cards/src/index.ts")
  );
  const {
    DEFAULT_DECK_INDEX,
    LEADER_DECKS,
    LEADER_IDS,
    SELECTABLE_DECK_IDS,
    copyLimit,
    isEventRestricted,
  } = await import(path.join(repoRoot, "packages/decks/src/index.ts"));

  // Parse BANNED_CARDS and BANNED_PAIRS directly from packages/decks/src/legality.ts
  // so we never drift from open-optcg's authoritative legality module.
  const legalitySrc = fs.readFileSync(
    path.join(repoRoot, "packages/decks/src/legality.ts"),
    "utf8",
  );

  const bannedCardsMatch = legalitySrc.match(
    /const\s+BANNED_CARDS\s*=\s*new\s+Set\(\[([\s\S]*?)\]\);/,
  );
  if (!bannedCardsMatch) {
    throw new Error("Could not parse BANNED_CARDS from packages/decks/src/legality.ts");
  }
  const bannedCards = [...bannedCardsMatch[1]!.matchAll(/"([^"]+)"/g)]
    .map((m) => m[1]!)
    .sort();
  const bannedSet = new Set(bannedCards);

  const bannedPairsMatch = legalitySrc.match(
    /const\s+BANNED_PAIRS[\s\S]*?=\s*\[([\s\S]*?)\];/,
  );
  if (!bannedPairsMatch) {
    throw new Error("Could not parse BANNED_PAIRS from packages/decks/src/legality.ts");
  }
  const bannedPairs: [string, string][] = [
    ...bannedPairsMatch[1]!.matchAll(/\[\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\]/g),
  ].map((m) => [m[1]!, m[2]!]);

  const cards: Record<string, unknown> = {};
  for (const cardNumber of [...cardRegistry.keys()].sort()) {
    const def = cardRegistry.get(cardNumber)!;
    const facts = cardFacts(cardNumber);
    const stdLegality = cardFormatLegality(cardNumber, "standard");
    cards[cardNumber] = {
      cardNumber,
      name: facts.name,
      category: facts.category,
      cost: facts.cost,
      power: facts.power,
      counter: facts.counter,
      colors: facts.colors ?? [],
      types: facts.types ?? [],
      attribute: facts.attribute ?? null,
      keywords: facts.keywords ?? [],
      donRequirement: facts.donRequirement ?? 0,
      hasTrigger: Boolean(facts.hasTrigger),
      copyLimit: copyLimit(def),
      standardLegal: Boolean(stdLegality.legal),
      standardReason: stdLegality.legal ? "" : String(stdLegality.reason ?? ""),
      banned: bannedSet.has(cardNumber),
      eventRestricted: Boolean(isEventRestricted(def)),
      deckTypeRestriction: def.rules.deckTypeRestriction ?? "",
      deckEventCostLimit: def.rules.deckEventCostLimit ?? null,
      deckCostLimit: def.rules.deckCostLimit ?? null,
    };
  }

  const communityDecksByLeader: Record<
    string,
    { id: string; isDefault: boolean; cards: Record<string, number> }[]
  > = {};
  for (const leader of [...LEADER_IDS].sort()) {
    const lists = LEADER_DECKS[leader] ?? [];
    const defIdx = DEFAULT_DECK_INDEX[leader] ?? 0;
    communityDecksByLeader[leader] = lists.map((cardsMap: Record<string, number>, idx: number) => ({
      id: `${leader}#${idx}`,
      isDefault: idx === defIdx,
      cards: Object.fromEntries(
        Object.entries(cardsMap)
          .filter(([, q]) => q > 0)
          .sort(([a], [b]) => a.localeCompare(b)),
      ),
    }));
  }

  const metaShelfDecks = [...SELECTABLE_DECK_IDS].sort().map((id: string) => {
    const hashIdx = id.indexOf("#");
    const leader = id.slice(0, hashIdx);
    const idx = Number(id.slice(hashIdx + 1));
    const cardsMap = (LEADER_DECKS[leader] ?? [])[idx] ?? {};
    return {
      id,
      leader,
      cards: Object.fromEntries(
        Object.entries(cardsMap)
          .filter(([, q]) => (q as number) > 0)
          .sort(([a], [b]) => a.localeCompare(b)),
      ),
    };
  });

  const payload = {
    version: 1,
    cardCount: Object.keys(cards).length,
    bannedCards,
    bannedPairs,
    cards,
    communityDecksByLeader,
    metaShelfDecks,
  };

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, `${JSON.stringify(payload)}\n`);
  console.log(
    `Exported legality catalog -> ${outPath} (${Object.keys(cards).length} cards, ${bannedCards.length} banned, ${bannedPairs.length} banned pairs, ${Object.keys(communityDecksByLeader).length} leaders)`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
