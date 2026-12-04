# Mandi AI

A car buying and selling copilot for Pakistan: pricing reports and ready-to-post ads for
sellers, and price ranges, matching listings, grounded pros and cons, and ad scam checks for
buyers. Agents can take real actions (email a seller, book a viewing) only with the user's
approval.

**Snapshot, not live ads.** Mandi AI reasons over a PakWheels market snapshot (2025). Listings
are not live ads, prices are 2025 prices, and listing descriptions are synthetic (generated).
Mandi AI does not host listings or link to live PakWheels pages.

## What a price estimate means

A pricing report says what similar cars were **listed for** on PakWheels in 2025. It is not
a valuation of the car. The data has limits:

- **Asking prices, not sale prices.** These are ad prices. What a car actually sold for is
  usually lower and is not in the data.
- **Frozen in 2025.** Car prices in Pakistan move with the rupee, import duties and new-car
  prices, so the snapshot ages.
- **A sample, not the whole market.** About 62,000 PakWheels ads from a public dataset, with
  nothing from OLX, Facebook Marketplace, dealers or private sales.
- **No condition data.** Accident history, repainting, number of owners and token-tax status
  all affect a real price and none of them are in the rows.

The pricing agent does roughly what a person does when browsing PakWheels: it finds the
listings closest to the car (same model, nearest year and mileage), takes the middle of
their prices, and shows those comparables with a confidence level. The evals measure the
same thing: how well the range predicts the asking price of held-out 2025 listings.

Agents only see the data through the `market` MCP server, so a real product could point
that server at a licensed, live, sale-price feed without changing the agents.

Work in progress; see `CLAUDE.md` for the architecture and status, and `docs/decisions.md`
for design decisions. A full README comes with the demo.

## License

- **Code** is MIT licensed (see `LICENSE`).
- **Knowledge base** (`knowledge/`) is CC BY-SA 4.0 (see `knowledge/LICENSE`), because the car
  notes adapt Wikipedia content. Every source and its license is listed in
  `knowledge/SOURCES.md`.
- **Data:** the PakWheels dataset is not redistributed (`data/raw/` is git-ignored).
