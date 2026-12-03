# Mandi AI

A car buying and selling copilot for Pakistan: pricing reports and ready-to-post ads for
sellers, and price ranges, matching listings, grounded pros and cons, and ad scam checks for
buyers. Agents can take real actions (email a seller, book a viewing) only with the user's
approval.

**Snapshot, not live ads.** Mandi AI reasons over a PakWheels market snapshot (2025). Listings
are not live ads, prices are 2025 prices, and listing descriptions are synthetic (generated).
Mandi AI does not host listings or link to live PakWheels pages.

Work in progress; see `CLAUDE.md` for the architecture and status, and `docs/decisions.md`
for design decisions. A full README comes with the demo.

## License

- **Code** is MIT licensed (see `LICENSE`).
- **Knowledge base** (`knowledge/`) is CC BY-SA 4.0 (see `knowledge/LICENSE`), because the car
  notes adapt Wikipedia content. Every source and its license is listed in
  `knowledge/SOURCES.md`.
- **Data:** the PakWheels dataset is not redistributed (`data/raw/` is git-ignored).
