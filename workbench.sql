-- Search images using a sentence
-- Run each statement separately in a fresh development database.

CREATE TABLE unishop.equipment (id TEXT PRIMARY KEY, sport TEXT, colour TEXT);

INSERT INTO unishop.equipment VALUES ('A', 'Football', 'White'), ('B', 'Tennis', 'Green'), ('C', 'Basketball', 'Orange');

SELECT id, sport
FROM unishop.equipment
ORDER BY id;

SELECT id, sport
FROM unishop.equipment
WHERE colour = 'Orange';
