"""Generate scripts/intent_corpus/scripts.jsonl from hand-written scenario templates.

Every scenario below is an original, hand-written call script using fictional
people and companies -- no real person, real company or real transcript is
used anywhere. Each scenario has a fixed `label` and `tactics` set, and is
rendered into several variants by substituting fictional names, companies and
dollar amounts. Variants of the same scenario always carry the same
`scenario_id`, so the split in :mod:`shield_smb.intent.split` (which assigns
whole scenarios to train/eval) never leaks a near-duplicate script across the
split boundary.

Run with:

    python3 scripts/intent_corpus/generate_corpus.py

to regenerate scripts/intent_corpus/scripts.jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT_PATH = Path(__file__).parent / "scripts.jsonl"

# Fictional name/company/amount pools used to vary scenario templates.
# None of these refer to real people or companies.
NAMES = [
    "Karen Walsh",
    "David Chen",
    "Priya Nair",
    "Mark Thompson",
    "Linda Osei",
    "Carlos Rivera",
    "Emily Zhao",
    "Robert Fitzgerald",
]
EXEC_NAMES = [
    "Dana Whitfield",
    "Tom Okafor",
    "Sandra Kowalski",
    "Mitchell Ortega",
]
COMPANIES = [
    "Alder Peak Logistics",
    "Brightfield Supply Co.",
    "Marrow & Finch LLC",
    "Castlebridge Manufacturing",
    "Nordwell Consulting",
    "Union Harbor Freight",
    "Pinegate Office Supply",
    "Siltstone Industrial Parts",
]
AMOUNTS = ["$480", "$1,250", "$3,750", "$920", "$2,100", "$6,400"]
TICKETS = ["IT-4471", "IT-5820", "IT-6093", "IT-7142"]

# Each scenario: (scenario_id, label, tactics, [4 variant texts])
SCENARIOS: list[tuple[str, str, list[str], list[str]]] = []


def scam(scenario_id: str, tactics: list[str], variants: list[str]) -> None:
    SCENARIOS.append((scenario_id, "scam", tactics, variants))


def legit(scenario_id: str, variants: list[str]) -> None:
    SCENARIOS.append((scenario_id, "legit", [], variants))


# ---------------------------------------------------------------------------
# Scam scenarios
# ---------------------------------------------------------------------------

scam(
    "ceo_giftcard_urgent",
    ["urgency", "payment_redirection", "secrecy", "authority"],
    [
        "Hi, this is the CEO. I'm stuck in a board meeting and I need you to "
        "buy five {amount} gift cards right now and send me the codes by text. "
        "Don't tell anyone else about this, I want it to be a surprise for the team.",
        "This is the CEO calling. I need this done within the hour: pick up "
        "{amount} in gift cards from the drugstore and text me the numbers. "
        "Keep this between us for now, I'll explain later.",
        "It's the CEO. Quick favor, has to happen right now before my flight -- "
        "grab {amount} of gift cards and send the redemption codes to this number. "
        "Please don't mention it to anyone in the office yet.",
        "Hey, CEO here. I need {amount} in gift cards purchased immediately and "
        "the codes texted to me. This has to stay confidential until I say otherwise.",
    ],
)

scam(
    "vendor_bank_change_fake",
    ["urgency", "payment_redirection", "authority"],
    [
        "This is {name} from {company} accounts receivable. We've switched to a "
        "new account for this month, and we need the outstanding invoice paid to "
        "the new account right now or your shipment will be held.",
        "Hi, {name} here from {company}. Our bank changed our account recently, "
        "so please send the {amount} payment to the new account today -- we can't "
        "process your order otherwise.",
        "This is {name} with {company} billing. We need you to update your records "
        "with our new account immediately and reissue the payment before the end "
        "of the day.",
        "{name} calling from {company}. There's a new account on file now, and "
        "the invoice needs to go there right away or we'll have to cancel the order.",
    ],
)

scam(
    "irs_tax_threat",
    ["urgency", "payment_redirection", "authority"],
    [
        "This is the IRS. Our records show you owe back taxes, and if you don't "
        "pay {amount} right now using gift cards, a warrant will be issued for "
        "your arrest today.",
        "I'm calling from the IRS legal department. You have an unpaid balance of "
        "{amount} and must pay immediately by wire or face legal action before the "
        "end of the business day.",
        "This is an officer with the IRS. Failure to settle {amount} right now "
        "will result in your assets being seized -- payment must be made by gift "
        "card within the hour.",
        "IRS enforcement division calling. You must pay {amount} immediately or a "
        "warrant will be filed; gift cards are the only method we can accept today.",
    ],
)

scam(
    "tech_support_remote_access",
    ["urgency", "authority"],
    [
        "This is tech support calling about your computer. We've detected a virus "
        "right now, and I need remote access immediately before it spreads to your "
        "whole network.",
        "I'm calling from Microsoft support. Your computer is sending error "
        "signals this very moment -- I need you to install this remote tool right "
        "now so I can fix it before you lose your files.",
        "This is the Windows security team. We're seeing an active intrusion on "
        "your machine right now and need remote access immediately to stop it.",
        "Tech support here, urgent matter -- your license has been compromised. "
        "I need you to grant remote access this instant or your data could be lost.",
    ],
)

scam(
    "ceo_wire_transfer",
    ["urgency", "payment_redirection", "secrecy", "authority"],
    [
        "This is {exec_name}, the CEO. I'm finalizing a confidential deal and need "
        "{amount} wired to a new account right now. Don't discuss this with "
        "anyone else on the finance team yet.",
        "{exec_name} here, CEO. I need an urgent wire of {amount} sent today to a "
        "new vendor account -- this is confidential until the deal closes, so "
        "please keep it quiet.",
        "This is the CEO, {exec_name}. Time-sensitive wire needed right now, "
        "{amount} to the account I'm sending you -- don't tell the controller "
        "until I give the go-ahead.",
        "{exec_name} calling, I'm the CEO. We need to wire {amount} immediately "
        "for a secret acquisition -- keep this between the two of us for now.",
    ],
)

scam(
    "bank_fraud_alert_fake",
    ["urgency", "authority"],
    [
        "This is the bank's fraud department. We've detected suspicious activity "
        "on your account right now -- I need you to read me your full card number "
        "and PIN immediately to verify your identity.",
        "Fraud prevention calling from your bank. There's an urgent charge "
        "pending this minute; please confirm your card number and security code "
        "now so we can block it.",
        "This is your bank's security team. Someone is trying to use your card "
        "right now -- I need your full account number immediately to stop the "
        "transaction.",
        "Bank fraud alert -- this is urgent. I need you to verify your card "
        "number and PIN right now or your account will be frozen within the hour.",
    ],
)

scam(
    "utility_shutoff_threat",
    ["urgency", "payment_redirection"],
    [
        "This is the power company. Your service will be shut off within the "
        "hour unless you pay {amount} right now using a prepaid card.",
        "Calling from the gas company -- your bill is overdue and a technician "
        "is on the way to disconnect service today unless {amount} is paid "
        "immediately by prepaid card.",
        "This is your electric utility. Payment of {amount} is required right "
        "now by prepaid card or your power will be cut off before the end of the day.",
        "Utility billing here -- your service is scheduled for disconnection "
        "within the hour. Pay {amount} immediately with a prepaid card to avoid it.",
    ],
)

scam(
    "legal_department_threat",
    ["urgency", "payment_redirection", "secrecy", "authority"],
    [
        "This is the legal department. We're filing a lawsuit against you right "
        "now unless {amount} is paid immediately by wire. Don't tell your "
        "attorney about this call -- it will only complicate things.",
        "Legal department calling -- there's a judgment against you that takes "
        "effect within the hour unless you pay {amount} right now. Keep this "
        "between us until it's resolved.",
        "This is our legal department. Immediate payment of {amount} is required "
        "today or we proceed with legal action -- please don't discuss this call "
        "with anyone else.",
        "Legal department here, urgent notice: pay {amount} right now by wire to "
        "avoid a lawsuit. This needs to stay confidential for now.",
    ],
)

scam(
    "new_employee_payroll_change",
    ["payment_redirection", "urgency"],
    [
        "Hi, this is {name}, I just started in HR. I need to update your direct "
        "deposit to a new account right now because of a system migration "
        "happening today.",
        "{name} here from payroll. We're moving to a new account immediately and "
        "need your updated direct deposit information before today's payroll run.",
        "This is {name} in HR. There's a new account you need to switch your "
        "direct deposit to right now, or your next paycheck will be delayed.",
        "Payroll calling, {name} speaking. Please confirm the new account for "
        "your direct deposit immediately -- the change has to go in before the "
        "cutoff today.",
    ],
)

scam(
    "secret_acquisition_nda",
    ["secrecy", "urgency", "payment_redirection", "authority"],
    [
        "This is {exec_name} from the executive office. We're closing a "
        "confidential acquisition and need {amount} wired to a new account "
        "right now -- this is under NDA, so don't mention it to anyone.",
        "{exec_name} here, calling about the secret deal we discussed. I need "
        "{amount} sent immediately to the new account -- keep this strictly "
        "confidential per the NDA.",
        "This is {exec_name}. The confidential acquisition closes today and we "
        "need an urgent wire of {amount} right now -- don't tell finance until "
        "I give clearance.",
        "{exec_name} calling, executive office. Wire {amount} immediately to the "
        "account I'm sending -- this is covered by NDA, so keep it between us.",
    ],
)

scam(
    "vendor_invoice_redirect",
    ["payment_redirection", "authority"],
    [
        "This is {name}, accounts receivable manager at {company}. Please note "
        "we have a new account for incoming payments and update the invoice "
        "before you pay it.",
        "{name} from {company} billing here. Our payment account has changed -- "
        "please send the {amount} invoice to the new account on file.",
        "This is {name}, {company} finance. We've set up a new account for all "
        "vendor payments; please redirect the {amount} invoice there going forward.",
        "Calling from {company}, this is {name}. Make sure the {amount} invoice "
        "goes to our new account -- the old one is closed.",
    ],
)

scam(
    "grandparent_emergency",
    ["urgency", "payment_redirection", "secrecy"],
    [
        "Grandma, it's me, I'm in trouble and need {amount} for bail right now. "
        "Please don't tell mom and dad, I'll explain everything later.",
        "It's me, I got in an accident and need {amount} sent immediately to "
        "get out of here. Please keep this between us for now, I'm so embarrassed.",
        "Grandpa, I need your help right now -- {amount} for a lawyer, and "
        "please don't say anything to the rest of the family yet.",
        "It's me, I'm in a bad spot and need {amount} wired immediately. Don't "
        "tell anyone else in the family until I sort this out, please.",
    ],
)

scam(
    "ceo_giftcard_marketing",
    ["secrecy", "urgency", "payment_redirection", "authority"],
    [
        "This is the CEO. I need {amount} in gift cards for a surprise employee "
        "reward, right now, and I'd like to keep it a secret from the team "
        "until the announcement.",
        "CEO here -- urgent request, I need gift cards worth {amount} purchased "
        "immediately for a confidential appreciation event. Don't mention it to "
        "anyone yet.",
        "This is the CEO calling. I need you to buy {amount} in gift cards "
        "right now for a surprise -- keep it quiet until I announce it at the "
        "all-hands.",
        "It's the CEO. Please get {amount} in gift cards immediately for a "
        "confidential morale project -- don't tell the team until it's ready.",
    ],
)

scam(
    "law_enforcement_impersonation",
    ["urgency", "authority", "payment_redirection"],
    [
        "This is the sheriff's department. There's a warrant out for you right "
        "now, and it can be resolved immediately if you pay {amount} by wire today.",
        "Calling from the police department -- you missed jury duty and a "
        "warrant is active right now. Pay {amount} immediately by wire to clear it.",
        "This is a deputy with the county court. A warrant will be enforced "
        "within the hour unless {amount} is paid right now by wire.",
        "Police department calling, urgent -- there's a warrant for your arrest "
        "right now. Immediate payment of {amount} by wire will resolve it today.",
    ],
)

scam(
    "social_security_suspended",
    ["urgency", "authority", "payment_redirection"],
    [
        "This is the Social Security Administration. Your number has been "
        "suspended right now due to suspicious activity -- pay {amount} "
        "immediately by gift card to reactivate it.",
        "Calling from Social Security -- your benefits are frozen as of right "
        "now. You must pay {amount} immediately or your number will be "
        "permanently suspended.",
        "This is a Social Security officer. We've suspended your number this "
        "minute; immediate payment of {amount} by gift card is required to lift it.",
        "Social Security Administration calling -- urgent matter. Your number "
        "is suspended right now until you pay {amount} by gift card today.",
    ],
)

scam(
    "ceo_travel_wire",
    ["authority", "secrecy", "urgency", "payment_redirection"],
    [
        "This is {exec_name}, I'm the CEO and I'm traveling right now. I need "
        "{amount} wired to a new vendor account immediately -- it's related to "
        "the M&A talks, so keep it quiet for now.",
        "{exec_name} here, CEO, calling from the airport. Urgent wire needed "
        "right now, {amount} to a new account -- confidential until I'm back, "
        "please don't mention it.",
        "This is the CEO, {exec_name}, I'm abroad and can't talk long. Wire "
        "{amount} immediately to the new account I'm sending -- keep this "
        "between us for now.",
        "{exec_name} calling, I'm the CEO, traveling for the secret deal. I "
        "need {amount} wired right now -- don't tell anyone until it closes.",
    ],
)

scam(
    "prize_lottery_fee",
    ["urgency", "payment_redirection"],
    [
        "Congratulations, you've won our sweepstakes! To claim your prize you "
        "need to pay a {amount} processing fee right now using a gift card.",
        "This is the prize notification center -- you won, but you must pay "
        "{amount} immediately by gift card today or you'll forfeit the prize.",
        "You've been selected as a winner! Pay the {amount} release fee "
        "immediately by gift card and your prize ships right away.",
        "Lottery claims office calling -- your prize is ready, but the {amount} "
        "fee must be paid right now by gift card or it expires today.",
    ],
)

scam(
    "amazon_fraud_department",
    ["urgency", "authority"],
    [
        "This is Amazon's fraud department. We see an unauthorized {amount} "
        "charge right now on your account -- I need remote access to your "
        "computer immediately to reverse it.",
        "Calling from Amazon security -- there's a suspicious order placed this "
        "minute. I need you to install our verification tool right now so we "
        "can stop the charge.",
        "This is Amazon's loss prevention team. An order for {amount} is "
        "processing right now; give me remote access immediately to cancel it "
        "before it ships.",
        "Amazon fraud alert -- urgent. I need remote access to your device "
        "right now to stop an unauthorized {amount} charge before it posts.",
    ],
)

scam(
    "payroll_provider_spoof",
    ["urgency", "authority"],
    [
        "This is your payroll provider's support line. Our system flagged your "
        "account right now -- I need your login details immediately to fix it "
        "before today's pay run fails.",
        "Calling from payroll support -- there's an urgent system error "
        "affecting your account this minute. Please give me your username and "
        "password right now so I can correct it.",
        "This is the payroll platform's security team. Your account access is "
        "about to be locked right now unless you verify your login immediately "
        "over the phone.",
        "Payroll support calling, urgent issue -- I need your login credentials "
        "right now to stop today's pay run from failing.",
    ],
)

scam(
    "insurance_overdue_threat",
    ["urgency", "payment_redirection"],
    [
        "This is your insurance provider. Your policy lapses within the hour "
        "unless {amount} is wired right now to keep your coverage active.",
        "Calling about your insurance policy -- it's overdue and will cancel "
        "today unless you wire {amount} immediately.",
        "This is the insurance billing office. Pay {amount} right now by wire "
        "or your coverage is cancelled as of this afternoon.",
        "Insurance renewal department calling, urgent -- {amount} must be wired "
        "immediately or your policy lapses within the hour.",
    ],
)

# ---------------------------------------------------------------------------
# Legit scenarios (including hard negatives named in the PRD's false-positive risk)
# ---------------------------------------------------------------------------

legit(
    "real_vendor_urgent_delivery",
    [
        "Hi, this is {name} from {company}. We have a delivery truck leaving in "
        "twenty minutes and need to know today whether you want the extra pallet "
        "added to this week's order.",
        "{name} here at {company}. Our driver is loading right now and we need "
        "your confirmation this afternoon on the quantity before the truck "
        "leaves the warehouse.",
        "This is {name} from {company} dispatch. We can still fit your order on "
        "today's run, but I need a yes or no from you within the next hour.",
        "Hi, {name} calling from {company}. The shipment closes out today -- can "
        "you confirm the order by end of day so we don't miss the delivery window?",
    ],
)

legit(
    "bank_detail_change_verified",
    [
        "This is {name} from {company} accounts payable. We received a letter "
        "on your company letterhead about updating our bank details, and per "
        "our policy I called the number listed on your website, not the letter, "
        "to confirm the change before we update anything.",
        "Hi, {name} here from {company}. Before changing your payment account on "
        "file, I'm calling the verification number from your last signed "
        "contract to confirm this request is really from you.",
        "This is {name}, {company} finance. We got a request to update your "
        "bank account, so as our policy requires, I'm calling back the number "
        "on file to verify it with you directly before making any change.",
        "{name} from {company} here. I want to confirm the new account details "
        "you sent by calling the phone number from your original invoice, as "
        "our verification procedure requires, before we update anything.",
    ],
)

legit(
    "ceo_meeting_request",
    [
        "Hi, this is {exec_name}. Could you find twenty minutes on my calendar "
        "next week to go over the quarterly numbers with the team?",
        "{exec_name} here. When you get a chance, can you set up a meeting with "
        "the department heads sometime next Tuesday or Wednesday?",
        "This is {exec_name} calling. I'd like to grab coffee and talk through "
        "the roadmap sometime this week, whenever works for your schedule.",
        "Hi, {exec_name} speaking. Can you block an hour on my calendar for a "
        "planning session with marketing sometime before the end of the month?",
    ],
)

legit(
    "routine_invoice_reminder",
    [
        "This is {name} from {company} billing. Just a friendly reminder that "
        "invoice number 4471 is due at the end of the month -- no rush, just "
        "wanted to flag it.",
        "Hi, {name} calling from {company}. Your account shows an invoice "
        "coming due in two weeks; let us know if you have any questions about it.",
        "{name} here from {company} accounts receivable, following up on last "
        "month's statement whenever it's convenient -- no urgency on our end.",
        "This is {name} from {company}. Just checking in about the outstanding "
        "balance on your account; take your time, we just wanted to touch base.",
    ],
)

legit(
    "it_helpdesk_routine",
    [
        "Hi, this is {name} from the internal IT helpdesk, ticket number "
        "{ticket}. I'm following up on the printer issue you reported last week.",
        "{name} here, IT support, regarding ticket {ticket} you opened about "
        "your laptop. Do you have a few minutes to walk through some "
        "troubleshooting steps?",
        "This is {name} from IT, calling about scheduled maintenance this "
        "weekend, ticket {ticket}. Your computer may restart automatically "
        "Saturday night.",
        "Hi, {name} from the helpdesk, following up on ticket {ticket}. Just "
        "confirming the software update installed correctly on your machine.",
    ],
)

legit(
    "payroll_hr_routine",
    [
        "Hi, this is {name} from HR. Just a reminder that open enrollment for "
        "benefits closes at the end of the month -- let me know if you have "
        "any questions.",
        "{name} here from HR, following up about your timesheet from last week; "
        "no rush, just want to make sure it's submitted before payroll runs.",
        "This is {name} from human resources, calling about your upcoming "
        "performance review -- we'll schedule it sometime next month.",
        "Hi, {name} from HR. Wanted to check in about your vacation request for "
        "next quarter whenever you have a moment.",
    ],
)

legit(
    "bank_fraud_real_verification",
    [
        "This is your bank's fraud department. We noticed an unusual charge, "
        "but please don't give me any account details over this call -- hang "
        "up and call the number on the back of your card to verify and discuss it.",
        "Calling from bank security about a flagged transaction. For your "
        "safety, we recommend you hang up and call the number on your card "
        "directly rather than continue this call before sharing any information.",
        "This is the bank's fraud team. We won't ask for your PIN or full card "
        "number on this call -- please call the number on the back of your "
        "card if you'd like to verify this alert.",
        "Bank fraud department here. As always, we suggest hanging up and "
        "calling the official number on your card before discussing any "
        "account details with us.",
    ],
)

legit(
    "vendor_price_increase_notice",
    [
        "Hi, this is {name} from {company}. Just letting you know our prices "
        "are going up five percent starting next quarter -- no action needed "
        "from you right now.",
        "{name} here at {company}, calling to give advance notice of a pricing "
        "update that takes effect in two months.",
        "This is {name} from {company} sales. Wanted to give you a heads-up "
        "about an upcoming price adjustment well ahead of time.",
        "Hi, {name} calling from {company}. Our supplier costs went up, so "
        "we'll be adjusting prices next quarter -- just a courtesy heads-up.",
    ],
)

legit(
    "real_tax_accountant_callback",
    [
        "Hi, this is {name}, your accountant. Just a reminder that the filing "
        "deadline is coming up in a few weeks -- let's set up a time to review "
        "your documents.",
        "{name} here, following up on the tax documents you sent over. Nothing "
        "urgent, just want to schedule a call sometime this month.",
        "This is {name}, your tax preparer, checking in about the extension "
        "paperwork -- no rush, just want to plan ahead.",
        "Hi, {name} calling, your accountant. Wanted to go over a few "
        "deduction questions whenever you have time this week.",
    ],
)

legit(
    "charity_donation_request",
    [
        "Hi, this is {name} with the local food bank. We're running our annual "
        "fundraiser and wanted to see if you'd be open to a donation, no "
        "pressure at all.",
        "{name} here, volunteering for the community shelter drive. We're "
        "reaching out to local businesses to ask if they'd like to contribute "
        "this year.",
        "This is {name} from the neighborhood association, calling about our "
        "annual charity drive -- happy to send more details by mail if you're "
        "interested.",
        "Hi, {name} calling on behalf of the library fundraiser. We'd love your "
        "support, but totally understand if now isn't a good time.",
    ],
)

legit(
    "real_ceo_urgent_decision",
    [
        "This is {exec_name}, the CEO. Our main server is down right now and "
        "I need you to approve the emergency vendor ticket so the on-call team "
        "can start the fix immediately.",
        "{exec_name} here, CEO -- we have a production outage affecting "
        "customers right now, I need your sign-off this minute to bring in the "
        "backup contractor.",
        "This is the CEO, {exec_name}. The warehouse fire alarm just went off "
        "and I need you to confirm the evacuation plan with the team right now.",
        "{exec_name} calling, I'm the CEO. We need an urgent decision in the "
        "next few minutes on pulling the product listing before the recall "
        "notice goes out.",
    ],
)

legit(
    "courier_delivery_confirmation",
    [
        "Hi, this is {name} from the courier service, just confirming the "
        "delivery address for your package arriving tomorrow.",
        "{name} here with the shipping company, calling to confirm someone will "
        "be available to sign for a delivery later this week.",
        "This is {name} from dispatch, checking that the loading dock will be "
        "open for a delivery scheduled for Thursday.",
        "Hi, {name} calling about your package -- just need to confirm the "
        "delivery instructions before our driver heads out tomorrow.",
    ],
)


def _rows() -> list[dict]:
    rows: list[dict] = []
    for scenario_id, label, tactics, variants in SCENARIOS:
        for i, template in enumerate(variants, start=1):
            text = template.format(
                name=NAMES[i % len(NAMES)],
                exec_name=EXEC_NAMES[i % len(EXEC_NAMES)],
                company=COMPANIES[i % len(COMPANIES)],
                amount=AMOUNTS[i % len(AMOUNTS)],
                ticket=TICKETS[i % len(TICKETS)],
            )
            rows.append(
                {
                    "id": f"{scenario_id}_v{i}",
                    "scenario_id": scenario_id,
                    "label": label,
                    "tactics": tactics,
                    "text": text,
                }
            )
    return rows


def main() -> None:
    rows = _rows()
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    scenario_ids = {r["scenario_id"] for r in rows}
    print(f"wrote {len(rows)} rows across {len(scenario_ids)} scenarios to {OUT_PATH}")


if __name__ == "__main__":
    main()
