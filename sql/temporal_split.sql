SELECT
    CASE
        WHEN YEAR(issue_date) BETWEEN 2011 AND 2012
            THEN 'train'
        WHEN YEAR(issue_date) = 2013
            THEN 'validation'
        WHEN YEAR(issue_date) = 2014
            THEN 'test'
        ELSE 'unexpected'
    END AS dataset_split,

    COUNT(*) AS total_loans,
    MIN(issue_date) AS earliest_date,
    MAX(issue_date) AS latest_date

FROM modeling_loans
GROUP BY dataset_split
ORDER BY earliest_date;