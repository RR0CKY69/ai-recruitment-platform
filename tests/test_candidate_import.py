from fastapi import HTTPException

from ml_project.candidate_import import parse_candidate_csv, summary_for


def test_candidate_csv_maps_common_headers_and_preserves_commas_in_summary():
    headers, mapping, rows = parse_candidate_csv(
        b"name,email_address,title,summary,years_of_experience,city,technical_skills\n"
        b"Ada Lovelace,ada@example.com,Engineer,\"Builds, tests, and ships systems.\",5,London,\"Python; SQL\"\n"
    )

    assert headers[:2] == ["name", "email_address"]
    assert mapping["full_name"] == "name"
    assert rows[0].full_name == "Ada Lovelace"
    assert rows[0].summary == "Builds, tests, and ships systems."
    assert rows[0].skills == ["Python", "SQL"]
    assert rows[0].experience_years == 5
    assert not rows[0].errors


def test_candidate_csv_reports_duplicate_rows_and_invalid_values():
    _headers, _mapping, rows = parse_candidate_csv(
        b"full_name,email,summary,experience_years,linkedin_url\n"
        b"First Person,first@example.com,Valid summary,3,https://linkedin.com/in/first\n"
        b"Duplicate Person,first@example.com,Another summary,not-a-number,not-a-url\n"
    )

    assert rows[1].duplicate is True
    assert any("Duplicate email" in error for error in rows[1].errors)
    assert any("whole number" in error for error in rows[1].errors)
    assert any("LinkedIn URL" in error for error in rows[1].errors)
    summary = summary_for(rows, job_id=None)
    assert summary["total_rows"] == 2
    assert summary["valid_rows"] == 1
    assert summary["invalid_rows"] == 1


def test_candidate_csv_skips_empty_rows_and_accepts_windows_encoding():
    _headers, _mapping, rows = parse_candidate_csv(
        "full_name,email,summary\nJosé García,jose@example.com,Profile summary\n\n".encode("cp1252")
    )

    assert len(rows) == 1
    assert rows[0].full_name == "José García"


def test_candidate_csv_rejects_more_than_two_thousand_rows():
    rows = ["full_name,email,summary"]
    rows.extend(f"Candidate {index},candidate-{index}@example.com,Summary" for index in range(2_001))

    try:
        parse_candidate_csv("\n".join(rows).encode())
    except HTTPException as error:
        assert "2000 rows" in str(error)
    else:
        raise AssertionError("Expected the row limit to be enforced")


def test_candidate_csv_rejects_fields_over_fifty_thousand_characters():
    content = f"full_name,email,summary\nCandidate,long@example.com,{'x' * 50_001}\n".encode()

    _headers, _mapping, parsed_rows = parse_candidate_csv(content)

    assert parsed_rows[0].errors == ["A field exceeds the maximum supported length."]


def test_candidate_csv_rejects_malformed_csv():
    malformed = b'full_name,email,summary\n"Unclosed,candidate@example.com,Summary\n'

    try:
        parse_candidate_csv(malformed)
    except HTTPException as error:
        assert "could not be read" in str(error)
    else:
        raise AssertionError("Expected malformed CSV to be rejected")
