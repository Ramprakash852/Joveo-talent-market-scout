"""The draft hiring plan (D94): the brief's own figures rearranged, with no new number and no LLM."""

from __future__ import annotations

from scout.hiring_plan import MAX_MUST_HAVES, hiring_plan, plan_markdown
from scout.models import ConvertedPay, Count, EvidencePosting
from tests.unit.test_framing import count, stats
from tests.unit.test_report import brief


def skill(name: str, postings: int, employers: int) -> Count:
    return count(name, postings).model_copy(update={"employers": employers})


def evidence(ids: list[str]) -> list[EvidencePosting]:
    return [
        EvidencePosting(
            ref=f"E{n}", id=i, title="Data Analyst", employer=None, place=None, posted=None, pay=None,
            url=None, in_evidence=True, insights=[],
        )
        for n, i in enumerate(ids, 1)
    ]  # fmt: skip


def a_brief(skills=None, lead=None, label="Competitive", converted=None, banner=None, ids=None, **market):
    """A finished brief with these skills, lead skills (named by 2+ employers) and outlook."""
    base = brief()
    skills = (
        skills
        if skills is not None
        else [skill("SQL", 5, 4), skill("Business Intelligence", 3, 2), skill("Python", 1, 1)]
    )
    lead = lead if lead is not None else ["SQL", "Business Intelligence"]
    rec = base.recommendations.model_copy(update={"lead_skills": lead, "salary_band_converted": converted})
    return base.model_copy(
        update={
            "market": stats(skills=skills, **market),
            "recommendations": rec,
            "hiring_outlook": base.hiring_outlook.model_copy(update={"label": label}),
            "banner": banner,
            "evidence": evidence(ids) if ids is not None else base.evidence,
        }
    )


def test_must_haves_are_the_lead_skills_and_nice_to_haves_the_rest():
    plan = hiring_plan(a_brief())
    assert [i.text for i in plan.must_haves] == [
        "SQL: named in 5 postings by 4 employers",
        "Business Intelligence (broad area): named in 3 postings by 2 employers",  # a field, not a tool
    ]
    assert [i.text for i in plan.nice_to_haves] == ["Python: named in 1 posting by 1 employer"]


def test_the_screening_bar_is_capped_and_overflow_lead_skills_become_nice_to_haves():
    names = [f"Skill {n}" for n in range(10)]
    plan = hiring_plan(a_brief(skills=[skill(n, 10 - k, 2) for k, n in enumerate(names)], lead=names))
    assert len(plan.must_haves) == MAX_MUST_HAVES
    assert [i.text.split(":")[0] for i in plan.nice_to_haves] == ["Skill 4", "Skill 5", "Skill 6", "Skill 7"]


def test_nice_to_haves_rank_the_other_skills_by_how_many_employers_name_them():
    lead = [f"Lead {n}" for n in range(5)]  # the brief lists at most five lead skills
    skills = [
        *(skill(n, 9, 3) for n in lead),
        skill("Boilerplate", 8, 1),  # many postings, one employer: D84 counts it once
        skill("Past the cap", 4, 2),  # named by two employers, beyond the brief's five
    ]
    plan = hiring_plan(a_brief(skills=skills, lead=lead))
    assert [i.text.split(":")[0] for i in plan.nice_to_haves] == ["Lead 4", "Past the cap", "Boilerplate"]


def test_a_brief_saved_before_employer_counts_still_gets_a_plan():
    old = [count("SQL", 5), count("Excel", 1)]  # employers None: saved before D84
    plan = hiring_plan(a_brief(skills=old, lead=["SQL"]))
    assert [i.text for i in plan.must_haves] == ["SQL: named in 5 postings"]
    assert [i.text for i in plan.nice_to_haves] == ["Excel: named in 1 posting"]


def test_each_line_names_its_postings_by_e_number():
    ids = [f"SQL-{i}" for i in range(5)] + ["Python-0"]
    plan = hiring_plan(a_brief(ids=ids))
    assert plan.must_haves[0].evidence == "E1, E2, E3, E4, E5"
    assert plan.nice_to_haves[0].evidence == "E6"
    assert plan.must_haves[1].evidence == ""  # its postings are not in the appendix: nothing to cite
    everything = hiring_plan(a_brief(ids=[f"SQL-{i}" for i in range(5)]))
    assert everything.must_haves[0].evidence == "all 5 evidence postings (E1-E5)"


def test_the_outlook_says_what_it_means_for_the_plan_with_the_median_when_pay_matters():
    hard = hiring_plan(a_brief(label="Hard to fill")).outlook.text
    assert hard.startswith("Hard to fill (") and "Budget above the median" in hard
    assert "the assessment defines it as scarce talent or high demand" in hard  # a definition, not a fact
    assert "postings show demand only, not supply)" in hard  # D96
    assert (
        "The median disclosed salary is INR 1,450,000 (from 5 employer-disclosed salaries, low confidence)."
        in hard
    )
    usd = ConvertedPay(
        currency="USD",
        low=6_492,
        median=15_683,
        high=21_100,
        rate="1 USD = 92.43 INR",
        rates_date="2026-12-11",
    )
    assert "INR 1,450,000, about USD 15,700 (from 5" in hiring_plan(a_brief(converted=usd)).outlook.text
    easy = hiring_plan(a_brief(label="Favourable")).outlook.text
    assert "A standard ad at the market's usual pay" in easy and "median" not in easy


def test_the_level_and_work_mode_restate_only_what_postings_say():
    plan = hiring_plan(a_brief())
    assert plan.level.text == "Where postings state a level (20 of 48): 15 senior, 3 mid, 2 lead."
    assert plan.work_mode == "any (not specified); postings that say: 2 onsite (of 48)"
    senior = a_brief()
    senior = senior.model_copy(update={"request": senior.request.model_copy(update={"seniority": "senior"})})
    assert hiring_plan(senior).level.text.endswith("2 lead. Requested: senior.")
    silent = hiring_plan(a_brief(seniority_mix={"unknown": 48}, work_mode_mix={"unknown": 48}))
    assert silent.level.text == "None of the 48 postings for this job states a level."
    assert silent.work_mode == "any (not specified)"


def test_a_plan_is_a_draft_and_carries_the_brief_banner_first():
    plan = hiring_plan(a_brief(banner="Thin evidence: only 4 postings."))
    assert plan.caveats[0] == "Thin evidence: only 4 postings."
    assert plan.caveats[-1].startswith("A draft from the brief's own figures")
    assert plan.based_on == "48 relevant postings (56% of the 85 read), brief of 2026-12-13"


def test_no_evidence_gives_an_honest_empty_plan():
    plan = hiring_plan(a_brief(skills=[], lead=[], evidence=0, read=0, salary=None))
    assert plan.must_haves == [] and plan.nice_to_haves == []
    assert "No postings for this job were found" in " ".join(plan.caveats)
    assert plan.based_on.startswith("0 relevant postings (0% of the 0 read)")
    text = plan_markdown(plan)
    assert "- None: no skill is named by two or more employers." in text and "- None." in text


def test_the_markdown_has_each_section_and_escapes_text_from_postings():
    odd = "C# *and* [link](http://x)"
    plan = hiring_plan(a_brief(skills=[skill(odd, 3, 2)], lead=[odd]))
    text = plan_markdown(plan, "abc123")
    for heading in (
        "# Draft hiring plan: ",
        "## Screening bar",
        "## Level",
        "## What the hiring outlook means",
    ):
        assert heading in text
    assert "From the market brief (run abc123)" in text
    assert "[link](http://x)" not in text and "\\[link\\]" in text
    assert "> A draft from the brief" in text  # each caveat its own quote
