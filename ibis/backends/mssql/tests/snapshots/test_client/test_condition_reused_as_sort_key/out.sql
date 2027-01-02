SELECT
  IIF([t0].[b] <> 0, [t0].[i], [t0].[j]) AS [key],
  STRING_AGG([t0].[s], ',') WITHIN GROUP (ORDER BY
    CASE WHEN IIF([t0].[b] <> 0, [t0].[i], [t0].[j]) IS NULL THEN 1 ELSE 0 END,
    IIF([t0].[b] <> 0, [t0].[i], [t0].[j]) ASC) AS [s]
FROM [t] AS [t0]
GROUP BY
  IIF([t0].[b] <> 0, [t0].[i], [t0].[j])