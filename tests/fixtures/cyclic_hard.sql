-- A foreign-key cycle in which every column is NOT NULL, so nullable deferral
-- cannot break it. Parsing must succeed; building the dependency graph must
-- raise CyclicDependencyError naming the cycle.

CREATE TABLE alpha (
    alpha_id INTEGER PRIMARY KEY,
    beta_id  INTEGER NOT NULL,
    FOREIGN KEY (beta_id) REFERENCES beta (beta_id)
);

CREATE TABLE beta (
    beta_id  INTEGER PRIMARY KEY,
    alpha_id INTEGER NOT NULL,
    FOREIGN KEY (alpha_id) REFERENCES alpha (alpha_id)
);
