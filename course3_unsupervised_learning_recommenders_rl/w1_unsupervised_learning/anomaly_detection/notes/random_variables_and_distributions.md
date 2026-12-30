A random variable is the fixed, and deterministic measurement rule for the outcomes of a random data generating process.

The distinction between the three pieces:

- **The Data-Generating Process (DGP):** Produces the raw random outcome $\omega$ (e.g., flipping two coins and getting `HT`, or a server running at a specific instant).
- **The Random Variable $X$:** The **deterministic** measuring rule applied to that outcome (e.g., "count the heads," so $X(\text{HT}) = 1$; or "read CPU load percentage"). The rule itself never changes—only the outcome fed into it is random.
- **The Realization $x$:** The concrete number that pops out after the rule runs on one outcome ($x = 1$, or CPU = `74.2%`).

That’s why changing the measuring rule on the _exact same_ coin flips (like $X$ = count heads vs. $Y$ = do the coins match?) gives us two different random variables and two different distributions, even though the underlying DGP didn't change at all.

![alt text](image1.png)

Suppose you pick a random server at a random moment. That server at that moment is the outcome, and its CPU load is the random variable $X$. With the coins, we could work out the distribution by counting outcomes. With servers we can't, because nobody hands us the probabilities. We only have recorded values of $X$, and we have to estimate the distribution from them. That is what learning $p(x)$ from mostly normal data means.

We can measure the CPU load of any server we pick. What we don't know is the distribution of $X$: how likely each range of loads is. For fair coins, we could calculate the distribution, because "fair" told us the probability of every outcome. For servers, nothing tells us those probabilities, so we collect many readings and estimate the distribution from them. In anomaly detection, "learning $p(x)$" means making this estimate, using readings that are mostly from normally behaving servers.

The precise definitions

A random variable is a function that assigns a number to every possible outcome of a random experiment.
Its distribution specifies how probability is spread over the values that function can take.

The PMF of a discrete random variable is the function that gives, for each value, the probability that the variable equals that value.

$$p(x) = P(X = x)$$

The E[X] for a discrete X is the probability weighted sum of the values X can take. It's the center-of-mass of the distribution or the mean of the distribution, or the long-run average of $X$, it may not be a value $X$ can take.

$$E[X] = \sum_x x \, p(x)$$

Two quick invariants to keep straightLinearity always holds:

Even when variables aren't independent, $E[aX + bY] = aE[X] + bE[Y]$.

Not a realization or a mode: $E[X] = 0.60$ is a center-of-mass / long-run average, not a value $X$ can take (and not necessarily the most likely value).

In the chart, it's the point where the bars would balance if they had weight.
![alt text](image2.png)
