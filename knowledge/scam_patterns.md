---
title: Used-car ad scam patterns (Pakistan)
review_status: draft
status: OUTLINE - section bodies are written after checkpoint 2
sources: []   # filled in as each section is written; candidate sources are listed below
---

# Used-car ad scam patterns

The ad checker cites these sections by ID. **IDs are stable:** a section keeps its ID forever,
new patterns get the next free number, and a retired ID is never reused. Chunk IDs in
`knowledge_chunks` are `scam/SP-<n>`.

Every section uses the same template:

- **Description:** what the scam is and how it works.
- **Red-flag signals:** observable signals in the ad text, price or specs. The ad checker matches on these.
- **Example ad phrases:** 1-2 phrases in English and 1-2 in Roman Urdu, written by us, never copied from real ads.
- **Legitimate look-alikes:** honest situations that show the same signal (hard negatives for the eval, e.g. cheap but legit, urgent but legit). This tells the agent when one signal is not enough.
- **How a buyer can verify:** concrete checks.
- **Severity:** low / medium / high, with a short rule for when it escalates.
- **Sources:** official advisories where they exist; "No reliable source found" otherwise.

## SP-1. Price far below market

- Scope: asking price well below comparable listings for the same make, model, year and variant.
- Signals: price below the snapshot range from the market tools, especially when paired with SP-2, SP-4 or SP-10.
- Look-alikes: accident-repaired or high-mileage cars, unregistered or old-model cars, an urgent honest sale.
- Verify: compare with the market MCP's price stats, ask why it is cheap, and inspect before paying.
- Severity: medium alone; high combined with an advance-payment request.
- Candidate sources: NCCIA online-shopping advisory (don't trust offers that are too cheap). Read via news coverage; the official text is still to be found.

## SP-2. Advance payment / token money before viewing

- Scope: the seller asks for a "token", booking money or a deposit before the buyer has seen the car.
- Signals: payment requested before a viewing, a "many buyers waiting, send token to hold" line, a refundable-deposit promise.
- Look-alikes: a token paid at the in-person viewing, against a written receipt, is common practice.
- Verify: never pay before seeing the car and its original documents in person.
- Severity: high.
- Candidate sources: NCCIA advisory on advance payments to unknown sellers; FIA car-fraud arrest reports (ProPakistani 2017 and 2020, Daily Pakistan 2020).

## SP-3. Off-platform contact

- Scope: the ad pushes contact to WhatsApp only, a personal email, or an outside link and form.
- Signals: "WhatsApp only, no calls", a request to move off the listing site, links to unfamiliar sites.
- Look-alikes: many honest sellers prefer WhatsApp. This is a weak signal on its own.
- Verify: call the seller and meet in person; don't follow payment links.
- Severity: low alone; medium with SP-2 or SP-4.
- Candidate sources: NCCIA advisory (check seller credibility); general online-fraud warnings.

## SP-4. Overseas or absent seller

- Scope: the seller says they are abroad, posted elsewhere or in the military, and the car is "with an agent", in a warehouse or to be shipped or delivered.
- Signals: "I am abroad", "my agent will deliver", "the car is at the port", delivery after payment.
- Look-alikes: overseas Pakistanis do sell through relatives. A verifiable local representative with documents is fine.
- Verify: see the car and the person holding the original file. Check the registration owner via SP-8.
- Severity: high when combined with payment before viewing.
- Candidate sources: US FTC used-car guidance; a consumer-protection page on shipping and escrow scams. The Action Fraud and Minnesota AG pages could not be loaded, so replacements are needed.

## SP-5. Urgency pressure

- Scope: artificial deadlines that push the buyer to skip checks.
- Signals: "today only", "leaving the country tomorrow", "first come first served, pay now".
- Look-alikes: genuine urgent sales (relocation, medical need). Urgency without a payment demand is usually fine.
- Verify: refuse to skip the inspection or document checks whatever the deadline.
- Severity: low alone; medium or high with SP-2 or SP-10.
- Candidate sources: NCCIA advisory (immediate-payment pressure); FIA 2024 warning on scare tactics (Arab News).

## SP-6. Spec contradictions

- Scope: the ad's facts don't fit together: a variant or engine that didn't exist that year, the wrong transmission for a trim, a local assembly claim for a model that was never assembled here, or mismatched details between text and specs.
- Signals: contradictions the agent finds against the car knowledge notes (e.g. a 2015 Corolla "1.3 CVT") and the market data.
- Look-alikes: seller typos, and engine swaps that are disclosed.
- Verify: match the chassis and engine numbers with the registration book; ask the seller to explain.
- Severity: medium; high if the identity of the car itself is in doubt.
- Candidate sources: the car notes (knowledge/cars/*.md) for which variants existed in which years; Sindh Excise portal coverage (Express Tribune, 2012) on matching engine and chassis numbers.

## SP-7. Mileage tampering signs

- Scope: an odometer rolled back or a mileage claim that doesn't fit the car.
- Signals: very low mileage for the age (the listing's visible `is_mileage_suspect` signal), round or sequential numbers, wear that doesn't match the claimed mileage, imported cars with no auction sheet.
- Look-alikes: genuinely garaged second cars, and fresh imports with verified auction sheets.
- Verify: service records, an independent inspection, the auction sheet for imports.
- Severity: medium.
- Candidate sources: Dawn 2025-10-02 (pre-shipment inspection must confirm an untampered odometer on used imports); US FTC (vehicle history and independent inspection). NHTSA's odometer-fraud page returned 403, so an alternative is needed.

## SP-8. Document and registration problems

- Scope: an open transfer letter (car not transferred to the seller's name), a vehicle not registered to the seller, fake or duplicate registration books, non-customs-paid cars, stolen or snatched vehicles.
- Signals: "open letter", "file complete but not transferred", "duplicate file", "NCP / non-custom paid", "registration on someone else's name, no issue".
- Look-alikes: an open letter in an honest chain of sales is common but still risky; recently bought cars awaiting transfer.
- Verify: the provincial Excise online vehicle verification (Punjab MTMIS, Sindh Excise, Islamabad Excise) by registration number; match engine and chassis numbers; a police or CPLC stolen-vehicle check where available.
- Severity: high.
- Candidate sources: Express Tribune 2012 (Sindh Excise vehicle verification portal, stolen and snatched vehicle checks). Official Excise portals still to be read directly (Punjab MTMIS, excise.gos.pk, Islamabad Excise). The Punjab Police vehicle-verification page failed DNS lookup, so an alternative is needed.

## SP-9. Copied or stock photos

- Scope: photos taken from other ads, the manufacturer or stock sites, or photos that don't match the stated colour, variant or city.
- Signals: brochure or studio images, watermarks from other sites, the photo colour differing from the text, no photo of the number plate or odometer.
- Look-alikes: a seller adding one brochure photo next to real ones.
- Verify: a reverse image search; ask for a photo with today's date or a specific angle; view in person.
- Severity: medium (the ad checker only sees text for now, so this applies when the user describes the photos).
- Candidate sources: No reliable source found yet. Search consumer-protection guidance.

## SP-10. Risky payment methods

- Scope: payment routes that are hard to reverse or trace: mobile-wallet transfers to unknown accounts, third-party bank accounts, gift cards, crypto, a "company escrow" the seller picks, carrying large cash to an isolated place.
- Signals: "send to this JazzCash / Easypaisa number", "pay into my cousin's account", "use this escrow service".
- Look-alikes: bank transfer at the point of handover, after verification, to the registered owner.
- Verify: pay only the registered owner, only at handover, via a traceable bank channel, and choose any escrow service yourself.
- Severity: high.
- Candidate sources: State Bank of Pakistan public fraud-awareness advisories (to be found); NCCIA advisory; FIA 2021 report on advance payments by mobile wallet (to be read).

## SP-11. Impersonation of officials, platforms or banks

- Scope: messages claiming to be from police, FIA/NCCIA, customs, a bank or the listing platform, asking for "verification", "customs clearance" or "release" fees.
- Signals: fee demands for releasing a car, fake notices, threats of legal action.
- Look-alikes: none. Official bodies don't collect fees this way.
- Verify: contact the agency through its official helpline; never pay to "release" a car.
- Severity: high.
- Candidate sources: FIA warning on impersonators, June 2024 (Arab News; read); NCCIA helpline and complaint portal (via news coverage).

## SP-12. Inspection refusal

- Scope: the seller refuses an independent mechanic's inspection, a test drive, or a meeting at a verifiable place.
- Signals: "no inspection, car is 100% genuine", "meet at a petrol station, I can't bring the file".
- Look-alikes: reasonable limits, e.g. inspection at a named workshop at a set time.
- Verify: insist on an independent inspection; walk away if refused.
- Severity: medium; high with SP-2.
- Candidate sources: US FTC "Buying a Used Car From a Dealer" (April 2024; read: independent inspection, walk away if refused).

## Sources

To be written section by section. Each source is read before it is cited and listed with its
license in knowledge/SOURCES.md. Pages that could not be loaded (Action Fraud, Minnesota AG,
NHTSA odometer fraud, Punjab Police verification page) will not be cited unless they load
later.
