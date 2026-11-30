SELECT
  IIF([t2].[InSubquery(x)] <> 0, 1, 0) AS [InSubquery(x)]
FROM (
  SELECT
    CASE
      WHEN [t0].[x] IN (
        SELECT
          [t0].[x]
        FROM [t] AS [t0]
        WHERE
          [t0].[x] > 2
      )
      THEN 1
      WHEN NOT [t0].[x] IN (
        SELECT
          [t0].[x]
        FROM [t] AS [t0]
        WHERE
          [t0].[x] > 2
      )
      THEN 0
    END AS [InSubquery(x)]
  FROM [t] AS [t0]
) AS [t2]
