### Excel

- Occurrence ids in the year loss tables on the sheet (#1383, #1408): a last,
  optional `occurrence_ids` column on `PRO.CAP.YLT.STATS`,
  `PRO.CAP.YLT.OEP` and `PRO.CAP.TOWER.APPLY`. Losses of one year with the
  same id are one occurrence, a storm across two classes say: the largest
  occurrence, the OEP and the occurrence PMLs read occurrence totals, the
  occurrences are counted once, and a tower's layers read the occurrence's
  total and split their recovery back pro rata. A blank cell is a loss that
  is its own occurrence; the ids are whole numbers below 2^53, read as
  given, and cannot go with an hours clause. Without the column, or
  without a shared id, every result is as before, bit for bit.
