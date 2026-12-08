"""Deterministic built-in synthetic benchmark generator across 5 realistic domains."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from positionscope.context.token_counter import TokenCounter
from positionscope.schemas import BenchmarkCase, ChunkRecord, DatasetRecord, DocumentRecord


@dataclass(frozen=True)
class _FactTemplate:
    domain: str
    topic: str
    question: str
    gold_answer: str
    aliases: Tuple[str, ...]
    passage: str
    difficulty: str


# 30 unambiguous, self-contained fact passages across 5 domains.
_FACT_BANK: List[_FactTemplate] = [
    # --- University Policies ---
    _FactTemplate(
        domain="university_policy",
        topic="attendance",
        question="What is the minimum attendance requirement for undergraduate laboratory courses at Northbridge University?",
        gold_answer="75%",
        aliases=("75 percent", "seventy-five percent"),
        passage=(
            "Northbridge University Academic Regulation 4.2 governs class participation across all faculties. "
            "Students enrolled in undergraduate laboratory courses must maintain a minimum attendance requirement of 75% "
            "of scheduled sessions to remain eligible for final practical assessments. Medical waivers require documentation "
            "submitted to the Registrar within five business days."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="university_policy",
        topic="grade_appeal",
        question="Within how many calendar days must a student submit a formal grade appeal after grades are posted?",
        gold_answer="14 calendar days",
        aliases=("14 days", "fourteen days", "fourteen calendar days"),
        passage=(
            "Under Northbridge University Assessment Policy 9.1, students who believe a final course grade reflects a clerical "
            "or procedural error may request an informal review with the instructor first. If unresolved, a formal grade appeal "
            "must be submitted to the Department Chair within 14 calendar days after official grades are posted."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="university_policy",
        topic="thesis_committee",
        question="How many faculty members must serve on a master's thesis examination committee?",
        gold_answer="3",
        aliases=("three", "3 faculty members", "three faculty members"),
        passage=(
            "Graduate Handbook Section 6.4 specifies the composition of thesis committees. Every master's thesis examination "
            "committee must include at least 3 faculty members, comprising the primary thesis advisor, one internal departmental "
            "reader, and one external member from a related academic unit."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="university_policy",
        topic="library_fines",
        question="What is the daily overdue fee for short-loan course reserve books at the Science Library?",
        gold_answer="$2.50",
        aliases=("2.50 dollars", "$2.50 per day", "2.50"),
        passage=(
            "The Science Library circulates high-demand course reserve textbooks on four-hour and twenty-four-hour loan periods. "
            "To ensure fair access before midterm exams, short-loan course reserve books accrue an overdue fee of $2.50 per day, "
            "capped at the replacement value of the volume."
        ),
        difficulty="medium",
    ),
    _FactTemplate(
        domain="university_policy",
        topic="transfer_credits",
        question="What is the maximum number of transfer credits an incoming undergraduate may apply toward a bachelor's degree?",
        gold_answer="60 credits",
        aliases=("60", "sixty credits", "60 semester credits"),
        passage=(
            "Admissions Transfer Guidelines Section 2.7 state that accredited coursework completed with a grade of C or higher "
            "is eligible for evaluation. Incoming undergraduates may apply a maximum of 60 credits toward a 120-credit bachelor's "
            "degree, ensuring that at least half of degree requirements are completed in residence."
        ),
        difficulty="medium",
    ),
    _FactTemplate(
        domain="university_policy",
        topic="leave_of_absence",
        question="What is the maximum consecutive duration allowed for an approved academic leave of absence?",
        gold_answer="2 semesters",
        aliases=("two semesters", "2", "one academic year"),
        passage=(
            "Students in good academic standing may pause enrollment for personal, medical, or research reasons without losing "
            "matriculated status. An approved academic leave of absence may last for a maximum consecutive duration of 2 semesters, "
            "after which formal readmission is required."
        ),
        difficulty="medium",
    ),
    # --- Product Specifications ---
    _FactTemplate(
        domain="product_specs",
        topic="battery_life",
        question="What is the rated continuous battery life of the HelioTrack Pro GPS watch in dual-band mode?",
        gold_answer="36 hours",
        aliases=("36", "thirty-six hours"),
        passage=(
            "HelioTrack Pro Technical Datasheet Rev 3.1: The wearable chassis houses a 420 mAh lithium-polymer cell paired with "
            "a low-power GNSS chipset. In high-precision dual-band GPS mode, the HelioTrack Pro delivers a rated continuous battery "
            "life of 36 hours, extending to 18 days in standard smartwatch mode."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="product_specs",
        topic="water_resistance",
        question="What water resistance rating does the AquaPulse X4 underwater sensor carry?",
        gold_answer="IP68",
        aliases=("ip68", "IP68 rating"),
        passage=(
            "Environmental durability testing for the AquaPulse X4 marine telemetry module was completed under IEC 60529 protocols. "
            "The sealed anodized aluminum enclosure carries a certified IP68 water resistance rating, supporting continuous submersion "
            "down to 15 meters in freshwater and coastal conditions."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="product_specs",
        topic="operating_temp",
        question="What is the minimum operating temperature for the CryoNode M2 industrial gateway?",
        gold_answer="-40°C",
        aliases=("-40 C", "-40 degrees Celsius", "minus 40 degrees Celsius"),
        passage=(
            "CryoNode M2 Hardware Manual Chapter 2 details thermal operating envelopes for outdoor substation deployments. "
            "The industrial gateway operates reliably from a minimum operating temperature of -40°C up to +75°C without active fans, "
            "using passive aluminum heatsink fins."
        ),
        difficulty="medium",
    ),
    _FactTemplate(
        domain="product_specs",
        topic="warranty_period",
        question="How long is the standard hardware warranty on the LuminaDesk 4K reference monitor?",
        gold_answer="3 years",
        aliases=("3", "three years", "36 months"),
        passage=(
            "LuminaDesk Display Support Terms: Every LuminaDesk 4K reference monitor undergoes factory color calibration to Delta E < 1.5 "
            "prior to shipment. The unit is covered by a standard hardware warranty of 3 years, including zero-bright-dot panel replacement "
            "and advance courier exchange."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="product_specs",
        topic="charging_wattage",
        question="What is the maximum USB-C Power Delivery input wattage supported by the VoltDock 900?",
        gold_answer="140W",
        aliases=("140 watts", "140 W", "140"),
        passage=(
            "VoltDock 900 Power Architecture Specification: The desktop hub integrates three downstream USB-A ports, dual DisplayPort "
            "outputs, and a dedicated upstream USB-C EPR controller. The hub supports a maximum USB-C Power Delivery input wattage of 140W, "
            "delivering up to 100W host charging while reserving 40W for attached peripherals."
        ),
        difficulty="medium",
    ),
    _FactTemplate(
        domain="product_specs",
        topic="sample_rate",
        question="What is the maximum audio sampling rate supported by the StudioBridge S8 interface?",
        gold_answer="192 kHz",
        aliases=("192kHz", "192 kilohertz"),
        passage=(
            "StudioBridge S8 Audio Converter Sheet: Equipped with eight Class-A microphone preamplifiers and dual internal word-clock "
            "oscillators, the StudioBridge S8 supports 24-bit conversion at a maximum audio sampling rate of 192 kHz over USB-C and ADAT optical."
        ),
        difficulty="medium",
    ),
    # --- Employee Handbook ---
    _FactTemplate(
        domain="employee_handbook",
        topic="home_office_stipend",
        question="What is the annual home-office ergonomic stipend provided to full-time remote employees at Veridian Labs?",
        gold_answer="$750",
        aliases=("750 dollars", "$750 per year", "750"),
        passage=(
            "Veridian Labs Employee Handbook Section 5.3 outlines remote workspace benefits. Full-time remote employees receive an annual "
            "home-office ergonomic stipend of $750 for chairs, standing desks, lighting, or external monitors. Receipts must be submitted "
            "through the expense portal before December 15 each year."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="employee_handbook",
        topic="parental_leave",
        question="How many weeks of fully paid parental leave does Veridian Labs offer to eligible employees?",
        gold_answer="16 weeks",
        aliases=("16", "sixteen weeks"),
        passage=(
            "Benefits Guide Section 8.2: Supporting working families is a core pillar of Veridian Labs leave policy. All full-time "
            "employees with at least six months of tenure are eligible for 16 weeks of fully paid parental leave following the birth, "
            "adoption, or foster placement of a child."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="employee_handbook",
        topic="pto_carryover",
        question="What is the maximum number of unused vacation days an employee may carry over into the next calendar year?",
        gold_answer="10 days",
        aliases=("10", "ten days", "10 vacation days"),
        passage=(
            "Paid Time Off Policy 3.4 encourages employees to rest regularly throughout the year. While full-time staff accrue twenty "
            "vacation days annually, employees may carry over a maximum of 10 days of unused vacation into the next calendar year; "
            "balances above that threshold expire on January 1 unless mandated otherwise by local law."
        ),
        difficulty="medium",
    ),
    _FactTemplate(
        domain="employee_handbook",
        topic="learning_budget",
        question="What is the yearly professional development budget allocated per employee for courses and conferences?",
        gold_answer="$2,000",
        aliases=("2000", "$2000", "2,000 dollars", "two thousand dollars"),
        passage=(
            "Career Growth & Learning Policy 7.1: Veridian Labs allocates a yearly professional development budget of $2,000 per "
            "employee to cover accredited online courses, technical books, certification exams, and industry conference registrations "
            "approved by the employee's manager."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="employee_handbook",
        topic="oncall_comp_time",
        question="How many compensatory rest hours does an engineer earn for completing a weekend on-call rotation?",
        gold_answer="8 hours",
        aliases=("8", "eight hours", "one full day"),
        passage=(
            "Engineering Reliability Handbook Section 4.6 defines on-call compensation and recovery time. Any engineer who completes a "
            "scheduled weekend primary on-call rotation earns 8 hours of compensatory rest time, which must be scheduled within the "
            "following thirty calendar days."
        ),
        difficulty="hard",
    ),
    _FactTemplate(
        domain="employee_handbook",
        topic="security_reporting",
        question="Within how many hours must an employee report a lost or stolen company laptop to IT Security?",
        gold_answer="4 hours",
        aliases=("4", "four hours"),
        passage=(
            "Information Security Incident Protocol 2.1: Rapid containment minimizes credential and data exposure. If a company-issued "
            "laptop or mobile device is lost or stolen, the employee must notify the IT Security hotline within 4 hours of discovering "
            "the loss so remote disk wipe procedures can be initiated."
        ),
        difficulty="medium",
    ),
    # --- Travel & Booking Policies ---
    _FactTemplate(
        domain="travel_policy",
        topic="meal_per_diem",
        question="What is the standard daily domestic meal per diem limit for business travel?",
        gold_answer="$75",
        aliases=("75 dollars", "$75 per day", "75"),
        passage=(
            "Corporate Travel Policy Section 3.2 sets reimbursement ceilings for domestic trips. Travelers are reimbursed for actual "
            "itemized meal expenses up to a standard daily domestic meal per diem limit of $75, excluding alcohol. Client entertainment "
            "dinners require a separate attendee list and pre-approval."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="travel_policy",
        topic="flight_booking_window",
        question="How many days in advance should domestic business flights be booked to avoid requiring VP approval?",
        gold_answer="14 days",
        aliases=("14", "fourteen days", "two weeks"),
        passage=(
            "Airfare Booking Standard 2.4: To control ticket price volatility, domestic business flights must be booked at least "
            "14 days in advance through the corporate travel portal. Bookings made inside the two-week window require written "
            "justification and Vice President approval."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="travel_policy",
        topic="business_class_threshold",
        question="What minimum scheduled flight duration qualifies an employee for premium economy or business class seating?",
        gold_answer="8 hours",
        aliases=("8", "eight hours"),
        passage=(
            "Long-Haul Cabin Class Policy 2.8: Economy class is standard for all domestic and short regional flights. Single-leg "
            "international segments with a minimum scheduled flight duration of 8 hours qualify for premium economy or business class "
            "seating when booked via approved corporate carriers."
        ),
        difficulty="medium",
    ),
    _FactTemplate(
        domain="travel_policy",
        topic="hotel_cancellation",
        question="What is the latest time before check-in that a flexible hotel reservation at Horizon Inns can be cancelled without penalty?",
        gold_answer="48 hours",
        aliases=("48", "forty-eight hours", "2 days"),
        passage=(
            "Preferred Vendor Agreement — Horizon Inns: Corporate travelers booking flexible negotiated rates receive complimentary "
            "Wi-Fi and breakfast. Flexible reservations may be cancelled without penalty up to 48 hours prior to the local check-in "
            "time; later cancellations incur a one-night room charge."
        ),
        difficulty="medium",
    ),
    _FactTemplate(
        domain="travel_policy",
        topic="expense_deadline",
        question="Within how many days of returning from a trip must travel expense reports be submitted?",
        gold_answer="30 days",
        aliases=("30", "thirty days"),
        passage=(
            "Finance Reimbursement Rule 6.1: Accurate quarterly accruals depend on timely reporting. All travel expense reports, "
            "accompanied by itemized receipts for charges exceeding $25, must be submitted within 30 days of returning from the trip."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="travel_policy",
        topic="rail_preference",
        question="Under what maximum trip distance does corporate policy prefer high-speed rail over short-haul air travel?",
        gold_answer="300 miles",
        aliases=("300", "three hundred miles"),
        passage=(
            "Sustainable Mobility Guideline 4.1: To lower Scope 3 travel emissions and reduce airport transit overhead, corporate policy "
            "prefers high-speed rail over short-haul flights for intercity trips under a maximum distance of 300 miles where direct "
            "rail service operates."
        ),
        difficulty="hard",
    ),
    # --- Technical Documentation ---
    _FactTemplate(
        domain="technical_docs",
        topic="rate_limit",
        question="What is the default burst rate limit for the DataPulse v2 REST API on the Standard tier?",
        gold_answer="120 requests per minute",
        aliases=("120 rpm", "120 req/min", "120"),
        passage=(
            "DataPulse v2 API Reference — Rate Limiting: Each API key is evaluated using a sliding token bucket enforced at the edge "
            "gateway. Accounts on the Standard tier receive a default burst rate limit of 120 requests per minute; exceeding this "
            "threshold returns HTTP 429 with a Retry-After header."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="technical_docs",
        topic="jwt_expiry",
        question="What is the default expiration lifetime of an access token issued by the AuthCore OAuth service?",
        gold_answer="15 minutes",
        aliases=("15 min", "900 seconds", "fifteen minutes"),
        passage=(
            "AuthCore Security Architecture Guide: Short-lived bearer tokens reduce blast radius if intercepted in transit. "
            "Access tokens issued by the AuthCore OAuth service have a default expiration lifetime of 15 minutes, while rotating "
            "refresh tokens remain valid for 7 days."
        ),
        difficulty="easy",
    ),
    _FactTemplate(
        domain="technical_docs",
        topic="snapshot_retention",
        question="How many days are automated daily PostgreSQL backups retained in the GridStore production cluster?",
        gold_answer="35 days",
        aliases=("35", "thirty-five days"),
        passage=(
            "GridStore Disaster Recovery Runbook 3.5: Point-in-time recovery is enabled via continuous WAL archiving to encrypted "
            "object storage. Automated daily PostgreSQL snapshots in the production cluster are retained for 35 days before lifecycle "
            "pruning moves monthly archive snapshots to cold storage."
        ),
        difficulty="medium",
    ),
    _FactTemplate(
        domain="technical_docs",
        topic="max_payload",
        question="What is the maximum JSON request payload size accepted by the IngestStream batch endpoint?",
        gold_answer="10 MB",
        aliases=("10 megabytes", "10MB", "10"),
        passage=(
            "IngestStream Batch API Specification: Clients may bundle up to 500 telemetry events into a single HTTP POST call to "
            "/v1/events/batch. The gateway enforces a maximum JSON request payload size of 10 MB; larger batches are rejected with "
            "HTTP 413 Payload Too Large."
        ),
        difficulty="medium",
    ),
    _FactTemplate(
        domain="technical_docs",
        topic="tls_version",
        question="What is the minimum TLS protocol version required for all external connections to MeshGateway?",
        gold_answer="TLS 1.3",
        aliases=("1.3", "TLSv1.3"),
        passage=(
            "MeshGateway Transport Security Policy: Legacy cipher suites and protocol downgrades are disabled across all public "
            "load balancers. Every external HTTPS connection to MeshGateway must negotiate a minimum protocol version of TLS 1.3 "
            "using forward-secret ephemeral key exchange."
        ),
        difficulty="hard",
    ),
    _FactTemplate(
        domain="technical_docs",
        topic="retry_backoff",
        question="What is the default maximum retry count configured in the QueueWorker SDK before routing a job to the dead-letter queue?",
        gold_answer="5 retries",
        aliases=("5", "five", "five retries"),
        passage=(
            "QueueWorker SDK Configuration Reference: Transient downstream failures are retried with exponential jitter starting at "
            "500 milliseconds. By default, the QueueWorker SDK executes a maximum of 5 retries before moving the failing message to "
            "the dead-letter queue for manual inspection."
        ),
        difficulty="hard",
    ),
]

# Additional domain-matched distractor passages so every case has ample distractors
# without leaking another case's exact question answer when not needed.
_EXTRA_DISTRACTORS: List[Tuple[str, str]] = [
    (
        "university_policy",
        "Campus Parking & Transit Notice: Semester parking permits are issued electronically via license plate recognition. "
        "Evening shuttle buses run between the North Dormitories and Engineering Hall on a ten-minute loop from 6:00 PM to midnight.",
    ),
    (
        "university_policy",
        "Academic Calendar Overview: Orientation week begins on the final Monday of August, with add/drop registration remaining "
        "open through the second Friday of the term. Commencement rehearsals are held in the Main Auditorium each May.",
    ),
    (
        "university_policy",
        "Student Club Funding Guidelines: Registered student organizations may request event grants from the Student Senate "
        "Finance Committee. Reimbursements for catering require itemized invoices and event attendance sign-in sheets.",
    ),
    (
        "university_policy",
        "Laboratory Safety Orientation: All students entering wet chemistry or laser optics laboratories must wear closed-toe "
        "shoes and ANSI-rated eye protection. Emergency eyewash stations are inspected weekly by Facilities Management.",
    ),
    (
        "product_specs",
        "Packaging & Recyclability Note: All retail cartons for the 2026 hardware line are manufactured from FSC-certified "
        "molded pulp fiber with soy-based inks. Quick-start manuals are printed in six languages and available as accessible PDFs.",
    ),
    (
        "product_specs",
        "Firmware Update Channel: Companion desktop utilities verify cryptographic Ed25519 signatures before flashing device "
        "firmware. Users can opt into quarterly stability releases or monthly preview builds through the settings panel.",
    ),
    (
        "product_specs",
        "Mounting Accessories Catalog: VESA 100x100 adapter brackets, braided 2-meter display cables, and magnetic dust filters "
        "are sold separately through authorized regional distributors.",
    ),
    (
        "product_specs",
        "Acoustic Profile Summary: Desktop workstations undergo anechoic chamber testing at one meter distance under idle and "
        "sustained load profiles to verify smooth fan ramp curves without tonal whine.",
    ),
    (
        "employee_handbook",
        "Office Visitor Check-In Procedure: All guests visiting headquarters must sign in at the lobby kiosk, wear a printed "
        "temporary badge, and remain escorted by their host employee while inside restricted engineering areas.",
    ),
    (
        "employee_handbook",
        "Internal Commuter Program: Employees working from regional hubs may enroll in pre-tax public transit passes and secure "
        "bicycle locker reservations via the Workplace Operations portal.",
    ),
    (
        "employee_handbook",
        "Peer Recognition Awards: Quarterly Spot Bonuses celebrate cross-functional collaboration, mentorship, and customer "
        "reliability improvements. Nominations are reviewed by a rotating committee of staff volunteers.",
    ),
    (
        "employee_handbook",
        "Document Retention Schedule: Signed employment agreements and payroll tax records are archived in encrypted HR systems "
        "according to statutory retention periods for each operating jurisdiction.",
    ),
    (
        "travel_policy",
        "Airport Ground Transportation: Rideshare economy tiers, licensed taxis, and airport express trains are reimbursable "
        "for transit between airports, hotels, and client offices. Luxury black-car services require executive exception.",
    ),
    (
        "travel_policy",
        "International Travel Advisories: Employees traveling abroad must register itineraries with the corporate travel safety "
        "desk to receive real-time weather, transit disruption, and embassy alerts.",
    ),
    (
        "travel_policy",
        "Loyalty Program Points: Travelers may retain personal airline frequent-flyer miles and hotel loyalty points earned "
        "during business travel, provided vendor selection follows lowest logical fare guidelines.",
    ),
    (
        "travel_policy",
        "Rental Car Insurance Coverage: When renting vehicles through preferred corporate agencies, travelers should decline "
        "redundant collision damage waivers where the corporate card provides primary coverage.",
    ),
    (
        "technical_docs",
        "Observability & Structured Logging: Services emit JSON logs containing trace_id, span_id, service_name, and HTTP "
        "status codes. Personally identifiable fields are scrubbed by middleware prior to log shipping.",
    ),
    (
        "technical_docs",
        "Blue-Green Deployment Overview: Production releases roll out to an isolated green target group, pass synthetic health "
        "probes, and gradually shift ingress traffic in 10%, 50%, and 100% increments.",
    ),
    (
        "technical_docs",
        "Schema Migration Checklist: Backward-compatible additive database migrations must deploy before application code "
        "references new columns. Destructive column drops are deferred to a subsequent release cycle.",
    ),
    (
        "technical_docs",
        "Webhook Signature Verification: Outbound webhook deliveries include an HMAC-SHA256 digest in the X-Webhook-Signature "
        "header and a Unix timestamp to guard against replay attacks.",
    ),
]


def generate_synthetic_benchmark(
    *,
    dataset_id: str = "synthetic_v1",
    name: str = "Built-in Synthetic Position Benchmark (v1)",
    num_cases: int = 30,
    seed: int = 42,
) -> Tuple[DocumentRecord, List[ChunkRecord], DatasetRecord, List[BenchmarkCase]]:
    """Generate a deterministic synthetic corpus and benchmark QA dataset.

    Each QA case points to a single unambiguous gold evidence chunk and has a
    deterministic pool of distractor chunk IDs drawn from the corpus.
    """
    if num_cases <= 0:
        raise ValueError("num_cases must be positive.")

    rng = random.Random(seed)
    counter = TokenCounter()

    # Deterministic selection/ordering of fact templates up to len(_FACT_BANK)
    indices = list(range(len(_FACT_BANK)))
    rng.shuffle(indices)
    selected_count = min(num_cases, len(_FACT_BANK))
    selected_templates = [_FACT_BANK[i] for i in indices[:selected_count]]

    doc_id = f"doc_{dataset_id}"
    source_filename = f"{dataset_id}_corpus.txt"

    chunks: List[ChunkRecord] = []
    fact_chunk_ids: List[str] = []

    # 1. Create chunks for all fact passages (even unselected facts serve as realistic distractors)
    all_templates_ordered = [_FACT_BANK[i] for i in indices]
    for idx, tpl in enumerate(all_templates_ordered):
        chunk_id = f"{dataset_id}_chunk_{idx:04d}"
        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                source_document_id=doc_id,
                source_filename=source_filename,
                page_number=(idx // 5) + 1,
                chunk_index=idx,
                text=tpl.passage,
                character_count=len(tpl.passage),
                token_count=counter.count(tpl.passage),
                tokenization_method=counter.method_name,
                metadata={"domain": tpl.domain, "topic": tpl.topic, "kind": "fact"},
            )
        )
        if idx < selected_count:
            fact_chunk_ids.append(chunk_id)

    # 2. Create extra distractor chunks
    base_idx = len(chunks)
    for offset, (domain, text) in enumerate(_EXTRA_DISTRACTORS):
        idx = base_idx + offset
        chunk_id = f"{dataset_id}_chunk_{idx:04d}"
        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                source_document_id=doc_id,
                source_filename=source_filename,
                page_number=(idx // 5) + 1,
                chunk_index=idx,
                text=text,
                character_count=len(text),
                token_count=counter.count(text),
                tokenization_method=counter.method_name,
                metadata={"domain": domain, "kind": "distractor"},
            )
        )

    all_chunk_ids = [c.chunk_id for c in chunks]
    chunk_domain_map: Dict[str, str] = {c.chunk_id: str(c.metadata.get("domain", "")) for c in chunks}

    # 3. Build benchmark cases with deterministic distractor pools
    # Prioritize same-domain distractors first (harder distractors), then cross-domain.
    cases: List[BenchmarkCase] = []
    for i, tpl in enumerate(selected_templates):
        ev_id = fact_chunk_ids[i]
        same_domain = [cid for cid in all_chunk_ids if cid != ev_id and chunk_domain_map[cid] == tpl.domain]
        other_domain = [cid for cid in all_chunk_ids if cid != ev_id and chunk_domain_map[cid] != tpl.domain]
        case_rng = random.Random(seed * 1009 + i)
        case_rng.shuffle(same_domain)
        case_rng.shuffle(other_domain)
        distractors = same_domain + other_domain

        cases.append(
            BenchmarkCase(
                case_id=f"case_{i + 1:04d}",
                dataset_id=dataset_id,
                question=tpl.question,
                gold_answer=tpl.gold_answer,
                answer_aliases=list(tpl.aliases),
                evidence_ids=[ev_id],
                distractor_ids=distractors,
                domain=tpl.domain,
                difficulty=tpl.difficulty,
                metadata={"topic": tpl.topic, "synthetic": True, "seed": seed},
            )
        )

    full_text_len = sum(c.character_count for c in chunks)
    doc = DocumentRecord(
        document_id=doc_id,
        filename=source_filename,
        file_type="txt",
        file_size_bytes=full_text_len,
        stored_path=None,
        extraction_method="synthetic_generator",
        status="ready",
        chunk_size=500,
        chunk_overlap=0,
        chunk_count=len(chunks),
        character_count=full_text_len,
        metadata={"synthetic": True, "seed": seed, "domains": sorted({t.domain for t in _FACT_BANK})},
    )
    dataset = DatasetRecord(
        dataset_id=dataset_id,
        name=name,
        description=(
            "Deterministic multi-domain synthetic QA benchmark (university policies, product specs, "
            "employee handbook, travel policies, technical docs) with known evidence IDs."
        ),
        source_type="synthetic",
        seed=seed,
        case_count=len(cases),
        chunk_count=len(chunks),
        metadata={"seed": seed, "max_distractors_per_case": len(all_chunk_ids) - 1},
    )
    return doc, chunks, dataset, cases


_MULTI_EVIDENCE_CASES: List[Tuple[str, str, str, Tuple[str, ...], str, str, str]] = [
    (
        "employee_handbook",
        "What is the combined annual dollar total of the Veridian Labs home-office ergonomic stipend and the yearly professional development budget?",
        "$2,750",
        ("2750", "$2750", "2,750 dollars"),
        "home_office_stipend",
        "learning_budget",
        "hard",
    ),
    (
        "travel_policy",
        "How many total days is the sum of the domestic flight advance-booking window and the post-trip travel expense submission deadline?",
        "44 days",
        ("44", "forty-four days"),
        "flight_booking_window",
        "expense_deadline",
        "hard",
    ),
    (
        "university_policy",
        "Which requires more calendar time: the formal grade appeal window or the maximum consecutive academic leave of absence?",
        "academic leave of absence",
        ("2 semesters", "leave of absence", "the maximum consecutive academic leave of absence"),
        "grade_appeal",
        "leave_of_absence",
        "medium",
    ),
    (
        "product_specs",
        "Does the HelioTrack Pro dual-band battery life exceed 24 hours, and what is the AquaPulse X4 water resistance rating? (Format: Yes/No, Rating)",
        "Yes, IP68",
        ("Yes IP68", "yes, ip68"),
        "battery_life",
        "water_resistance",
        "medium",
    ),
    (
        "technical_docs",
        "What are the AuthCore access token lifetime and the GridStore daily PostgreSQL backup retention period? (Format: X minutes, Y days)",
        "15 minutes, 35 days",
        ("15 minutes and 35 days", "15 min, 35 days"),
        "jwt_expiry",
        "snapshot_retention",
        "hard",
    ),
]


def generate_multi_evidence_benchmark(
    *,
    dataset_id: str = "synthetic_multi_v1",
    name: str = "Built-in Multi-Evidence Position Benchmark (v1)",
    seed: int = 42,
) -> Tuple[DocumentRecord, List[ChunkRecord], DatasetRecord, List[BenchmarkCase]]:
    """Generate a deterministic benchmark where every case requires TWO evidence chunks.

    Designed specifically to evaluate dual-edge placement (`balanced_edge`) vs baseline ordering.
    """
    doc, chunks, _single_ds, _single_cases = generate_synthetic_benchmark(
        dataset_id=dataset_id, name=name, num_cases=len(_FACT_BANK), seed=seed
    )
    topic_to_cid: Dict[str, str] = {
        str(c.metadata.get("topic", "")): c.chunk_id
        for c in chunks
        if c.metadata.get("kind") == "fact"
    }
    all_chunk_ids = [c.chunk_id for c in chunks]

    cases: List[BenchmarkCase] = []
    for idx, (domain, question, answer, aliases, topic1, topic2, diff) in enumerate(_MULTI_EVIDENCE_CASES):
        ev1 = topic_to_cid[topic1]
        ev2 = topic_to_cid[topic2]
        ev_set = {ev1, ev2}
        distractors = [cid for cid in all_chunk_ids if cid not in ev_set]
        rng = random.Random(seed * 2027 + idx)
        rng.shuffle(distractors)
        cases.append(
            BenchmarkCase(
                case_id=f"multi_{idx + 1:04d}",
                dataset_id=dataset_id,
                question=question,
                gold_answer=answer,
                answer_aliases=list(aliases),
                evidence_ids=[ev1, ev2],
                distractor_ids=distractors,
                domain=domain,
                difficulty=diff,
                metadata={"multi_evidence": True, "topics": [topic1, topic2], "seed": seed},
            )
        )

    ds = DatasetRecord(
        dataset_id=dataset_id,
        name=name,
        description=(
            "Deterministic 2-evidence synthetic QA benchmark requiring synthesis of two separate "
            "passages per question (ideal for evaluating balanced_edge dual-end placement)."
        ),
        source_type="synthetic",
        seed=seed,
        case_count=len(cases),
        chunk_count=len(chunks),
        metadata={"seed": seed, "multi_evidence": True, "evidence_per_case": 2},
    )
    return doc, chunks, ds, cases
