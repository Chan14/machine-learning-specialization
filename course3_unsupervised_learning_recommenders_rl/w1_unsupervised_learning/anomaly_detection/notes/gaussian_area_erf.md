# Area under the Gaussian: from Taylor series to the error function

Goal: compute the probability that a normally distributed value lands within $k$ standard deviations of its mean.

## Taylor series

If we know a function and its derivatives at one point $a$, we can approximate the function at a nearby point $x$.

- $a$: the point where the function is known
- $x$: the point where we want the value, near $a$
- $f(a)$: the known value of the function at $a$
- $f^{(n)}(a)$: the $n$-th derivative of $f$, evaluated at $a$
- $n!$: $n$ factorial, $1 \times 2 \times \dots \times n$, with $0! = 1$

Expanded form:

$$f(x) = f(a) + f'(a)\,(x-a) + \frac{f''(a)}{2!}(x-a)^2 + \frac{f'''(a)}{3!}(x-a)^3 + \dots$$

Compressed form:

$$f(x) = \sum_{n=0}^{\infty} \frac{f^{(n)}(a)}{n!}\,(x-a)^n$$

In words: start from the known value, then add corrections based on the slope, the curvature and the higher derivatives at $a$. This is the **Taylor series** of $f$ around $a$.

> It needs $f$ to have derivatives of every order at $a$, and the series to converge to $f$ at $x$. Both hold for every $x$ when $f$ is the exponential. Stopping after a few terms gives an approximation, usually best close to $a$.

## Maclaurin series for $e^x$

A Taylor series taken around $a = 0$ is called a **Maclaurin series**. Every derivative of $e^x$ is $e^x$, and $e^0 = 1$, so every $f^{(n)}(0)$ equals 1.

$$e^x = 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \frac{x^4}{4!} + \dots = \sum_{n=0}^{\infty} \frac{x^n}{n!}$$

To get the series for $e^{-x^2}$, put $-x^2$ wherever $x$ appears:

$$e^{-x^2} = 1 - x^2 + \frac{x^4}{2!} - \frac{x^6}{3!} + \frac{x^8}{4!} - \dots = \sum_{n=0}^{\infty} \frac{(-1)^n x^{2n}}{n!}$$

The signs alternate, and only even powers appear, so $e^{-x^2}$ is an even function: its value at $-x$ equals its value at $x$.

## Area under the Gaussian from $\mu - \sigma$ to $\mu + \sigma$

- $x$: a value of the random variable
- $\mu$: the mean of the distribution
- $\sigma$: the standard deviation of the distribution, $\sigma > 0$
- $P$: the area under the density curve between $\mu - \sigma$ and $\mu + \sigma$

$$P = \int_{\mu-\sigma}^{\mu+\sigma} \frac{1}{\sigma\sqrt{2\pi}}\, e^{-\frac{(x-\mu)^2}{2\sigma^2}}\, dx$$

Take the constant out of the integral:

$$P = \frac{1}{\sigma\sqrt{2\pi}} \int_{\mu-\sigma}^{\mu+\sigma} e^{-\frac{(x-\mu)^2}{2\sigma^2}}\, dx$$

Let $m = \frac{x-\mu}{\sqrt{2}\,\sigma}$, so $dx = \sqrt{2}\,\sigma\, dm$, and the limits become:

$$
\begin{aligned}
x = \mu-\sigma &\Rightarrow m = -\tfrac{1}{\sqrt{2}} \\
x = \mu+\sigma &\Rightarrow m = +\tfrac{1}{\sqrt{2}}
\end{aligned}
$$

$$P = \frac{\sqrt{2}\,\sigma}{\sigma\sqrt{2\pi}} \int_{-1/\sqrt{2}}^{1/\sqrt{2}} e^{-m^2}\, dm = \frac{1}{\sqrt{\pi}} \int_{-1/\sqrt{2}}^{1/\sqrt{2}} e^{-m^2}\, dm$$

Split at zero. The function $e^{-m^2}$ is even, so the two halves have equal area:

$$
\begin{aligned}
P &= \frac{1}{\sqrt{\pi}} \left( \int_{-1/\sqrt{2}}^{0} e^{-m^2}\, dm + \int_{0}^{1/\sqrt{2}} e^{-m^2}\, dm \right) \\
&= \frac{2}{\sqrt{\pi}} \int_{0}^{1/\sqrt{2}} e^{-m^2}\, dm
\end{aligned}
$$

Substitute the series:

$$P = \frac{2}{\sqrt{\pi}} \int_{0}^{1/\sqrt{2}} \left( 1 - m^2 + \frac{m^4}{2!} - \frac{m^6}{3!} + \frac{m^8}{4!} - \frac{m^{10}}{5!} + \dots \right) dm$$

Integrate term by term, using $\int m^k\, dm = \frac{m^{k+1}}{k+1}$:

$$P = \frac{2}{\sqrt{\pi}} \left[ m - \frac{m^3}{3} + \frac{m^5}{5 \cdot 2!} - \frac{m^7}{7 \cdot 3!} + \frac{m^9}{9 \cdot 4!} - \frac{m^{11}}{11 \cdot 5!} + \dots \right]_{0}^{1/\sqrt{2}}$$

> Integrating an infinite series one term at a time is not always allowed. It is here, because this power series converges for every $m$.

Every term is zero at $m = 0$, so only the upper limit $1/\sqrt{2}$ is left to plug in.

## The error function

The integral of $e^{-m^2}$ has no formula in elementary functions, so it gets its own name, the **error function** (erf).

$$\text{erf}(z) = \frac{2}{\sqrt{\pi}} \int_{0}^{z} e^{-m^2}\, dm$$

The input $z$ is the **upper limit** of the integral. Our upper limit is $1/\sqrt{2}$, so:

$$\boxed{P = \text{erf}\left(\frac{1}{\sqrt{2}}\right)}$$

### From the range to the input

For the range $\mu - k\sigma$ to $\mu + k\sigma$, where $k$ is the number of standard deviations, multiply $1/\sqrt{2}$ by $k$:

$$z = \frac{k}{\sqrt{2}}, \qquad P(\mu - k\sigma \le X \le \mu + k\sigma) = \text{erf}\left(\frac{k}{\sqrt{2}}\right)$$

Here $X$ is the normally distributed random variable. The answer depends only on $k$, not on $\mu$ or $\sigma$.

| Range | Input $z$ | erf($z$) | Percentage |
| --- | --- | --- | --- |
| $\mu \pm 1\sigma$ | $1/\sqrt{2}$ | 0.6827 | 68.27% |
| $\mu \pm 2\sigma$ | $\sqrt{2}$ | 0.9545 | 95.45% |
| $\mu \pm 3\sigma$ | $3/\sqrt{2}$ | 0.9973 | 99.73% |

### Libraries that compute it

| Function | Use it for |
| --- | --- |
| `math.erf` | A single number, Python standard library |
| `scipy.special.erf` | NumPy arrays |
| `torch.erf` | PyTorch tensors |
| `tf.math.erf` | TensorFlow tensors |

```python
import math

for k in (1, 2, 3):
    z = k / math.sqrt(2)
    print(k, round(math.erf(z), 4))
# 1 0.6827
# 2 0.9545
# 3 0.9973
```
