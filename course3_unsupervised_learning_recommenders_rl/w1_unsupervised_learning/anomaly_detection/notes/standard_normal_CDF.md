# Computing the cumulative distribution function value of a standard normal distribution at $X = a$

**Goal:** Find how much probability a standard normal distribution (mean $0$, standard deviation $1$) has at or below a point $a$, where $a$ is a specific value of $X$. The value of the cumulative distribution function (CDF) at $X=a$ gives us that number:

$$F(a) = P(X \le a)$$

The probability density function (PDF) of a normal distribution, denoted $f(s)$, is the probability per unit of width in a very narrow range around the value $s$, as that width shrinks to zero. It tells us how densely probability is packed there. It is also the rate at which the cumulative probability $F(s) = P(X \le s)$ rises at $s$.

$$f(s) = \lim_{\Delta s \to 0}\frac{P(s \le X \le s+\Delta s)}{\Delta s} = F'(s)$$

$f(s)$ is the height of the density curve at $s$, not a probability. For a continuous random variable, $P(X = s) = 0$ for every specific $s$. Probabilities are areas under the density curve. The total area under it is exactly $1$, because $X$ always takes a value in its support (the set of values $X$ can take).

$$\int_{-\infty}^{\infty} f(s)\,ds = 1$$

The CDF is the area under this curve up to $a$:

$$F(a) = \int_{-\infty}^{a} f(s)\,ds$$

> _The variable $s$ inside the integral on the right hand side represents the values $X$ can take up to from $-\infty$ to $a$. Since $a$ is already used in the integral as the specific value of X at which we stop, the variable inside the integral needs its own name._

## 1. The Gaussian integral

$$\int_{-\infty}^{\infty} e^{-x^2}\,dx = \sqrt{\pi}$$

> _The area under $e^{-x^2}$ over the whole horizontal axis is $\sqrt\pi$. Computing it needs a special method, because the indefinite integral has no closed-form solution._

## 2. The probability density of a standard normal distribution

For any normal distribution, with mean $\mu$ and standard deviation $\sigma$:

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}}\,e^{-\frac{(x-\mu)^2}{2\sigma^2}}$$

With $\mu = 0$ and $\sigma = 1$:

$$f(x) = \frac{1}{\sqrt{2\pi}}\,e^{-x^2/2}$$

## 3. Probability of a range

$$P(b < X \le c) = F(c) - F(b)$$

> _The area up to $c$, minus the area up to $b$._

## 4. The exponential series

This is the Maclaurin series, and it holds for every real $u$.

$$e^{u} = 1 + u + \frac{u^2}{2!} + \frac{u^3}{3!} + \cdots = \sum_{n=0}^{\infty}\frac{u^n}{n!}$$

$$e^{-u} = 1 - u + \frac{u^2}{2!} - \frac{u^3}{3!} + \cdots = \sum_{n=0}^{\infty}\frac{(-1)^n u^n}{n!}$$

$$e^{u^2} = 1 + u^2 + \frac{u^4}{2!} + \frac{u^6}{3!} + \cdots = \sum_{n=0}^{\infty}\frac{u^{2n}}{n!}$$

$$e^{-u^2} = 1 - u^2 + \frac{u^4}{2!} - \frac{u^6}{3!} + \cdots = \sum_{n=0}^{\infty}\frac{(-1)^n u^{2n}}{n!}$$

## 5. The erf function

$$\text{erf}(x) = \frac{2}{\sqrt\pi}\int_0^x e^{-p^2}\,dp$$

For a general $x$, the area from $0$ to $x$ under $e^{-p^2}$ has no closed-form solution.

> _"erf" is short for "error function". The bell curve can be used to model random errors in measurements. Historically, the erf function was used to find the probability that such an error stays within a distance $x$ of zero, which is the area under the bell curve from $-x$ to $x$. For an error with mean $0$ and variance $\tfrac12$, that probability is exactly $\text{erf}(x)$, for $x \ge 0$. Nothing in our calculation is an error; only the name comes from this use._
>
> $\text{erf}(0) = 0$, $\text{erf}(x) \to 1$ as $x \to \infty$, and $\text{erf}(-x) = -\text{erf}(x)$.

## 6. Goal: calculate $F(a)$

$$F(a) = \int_{-\infty}^{a} \frac{1}{\sqrt{2\pi}}\,e^{-s^2/2}\,ds$$

$$= \int_{-\infty}^{0} \frac{1}{\sqrt{2\pi}}\,e^{-s^2/2}\,ds + \int_{0}^{a} \frac{1}{\sqrt{2\pi}}\,e^{-s^2/2}\,ds$$

$$= \frac12 + \frac{1}{\sqrt{2\pi}}\int_{0}^{a} e^{-s^2/2}\,ds$$

> _The left part is half because the curve is symmetric about zero and the total area is $1$._

Let $p = \dfrac{s}{\sqrt2}$, so $ds = \sqrt2\,dp$. As $s$ ranges from $0$ to $a$, $p$ ranges from $0$ to $a/\sqrt2$.

$$F(a) = \frac12 + \frac{1}{\sqrt{2\pi}}\int_{0}^{a/\sqrt2} e^{-p^2}\,\sqrt2\,dp$$

$$= \frac12 + \frac{\sqrt2}{\sqrt{2\pi}}\int_{0}^{a/\sqrt2} e^{-p^2}\,dp$$

$$= \frac12 + \frac{1}{\sqrt{\pi}}\int_{0}^{a/\sqrt2} e^{-p^2}\,dp$$

$$= \frac12 + \frac12\,\text{erf}\!\left(\frac{a}{\sqrt2}\right)$$

> _This holds for every real $a$. For negative $a$, the erf value is negative, so $F(a)$ is less than $\tfrac12$._

**Apply the series expansion of $e^{-p^2}$**

$$e^{-p^2} = 1 - p^2 + \frac{p^4}{2!} - \frac{p^6}{3!} + \cdots = \sum_{n=0}^{\infty}\frac{(-1)^n p^{2n}}{n!}$$

Integrate one term at a time. This is allowed because the series converges uniformly on any finite interval.

$$\int_{0}^{a/\sqrt2} e^{-p^2}\,dp = \sum_{n=0}^{\infty}\frac{(-1)^n (a/\sqrt2)^{2n+1}}{n!\,(2n+1)}$$

$$\boxed{F(a) = \frac12 + \frac{1}{\sqrt\pi}\sum_{n=0}^{\infty}\frac{(-1)^n (a/\sqrt2)^{2n+1}}{n!\,(2n+1)}}$$

## 7. Computing $F(1)$ (sanity check)

$$F(1) = \frac12 + \frac{1}{\sqrt\pi}\sum_{n=0}^{\infty}\frac{(-1)^n (1/\sqrt2)^{2n+1}}{n!\,(2n+1)}$$

$$
\begin{aligned}
= \frac12 + \frac{1}{\sqrt\pi}\Big( &\underbrace{0.707107}_{n=0} - \underbrace{0.117851}_{n=1} + \underbrace{0.017678}_{n=2} \\
- &\underbrace{0.002105}_{n=3} + \underbrace{0.000205}_{n=4} - \underbrace{0.000017}_{n=5} + \cdots \Big)
\end{aligned}
$$

$$\approx \frac12 + \frac{1}{\sqrt\pi}\,(0.605017)$$

$$\approx 0.5 + 0.341345 = 0.841345$$

> _This matches the expected standard normal value, $0.8413$. Libraries also compute this in other ways._
