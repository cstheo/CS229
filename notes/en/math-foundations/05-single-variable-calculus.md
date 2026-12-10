# Single-Variable Calculus

[Learning path](README.md) · Previous: [Positive definiteness](04-eigenvalues-and-positive-definiteness.md) · Next: [Multivariable calculus](06-multivariable-calculus.md) · [中文版](../../zh/math-foundations/05-single-variable-calculus.md)

**Prerequisites:** ordinary algebra and graphs. **Goal:** understand derivatives and integrals from their definitions before using calculation rules.

## Functions and domains

A function assigns one output to each allowed input. Its **domain** specifies those inputs. For example, $f(x)=\log x$ has domain $x>0$, while $g(x)=x^2$ is defined for every real $x$.

Composition means feeding one function's output into another: $(f\circ g)(x)=f(g(x))$. The output of $g$ must belong to the domain of $f$.

Throughout these notes, $\log$ means the natural logarithm, the inverse of the exponential $e^x$.

## Limits and continuity

The statement $\lim_{x\to a}f(x)=L$ means $f(x)$ approaches $L$ as $x$ approaches $a$. It concerns nearby values; $f(a)$ may even be undefined.

For example:

$$
\lim_{x\to1}\frac{x^2-1}{x-1}
=\lim_{x\to1}(x+1)=2.
$$

The simplification is valid for $x\ne1$, which is enough for the limit. The original expression remains undefined at $1$.

A function is **continuous** at $a$ if it is defined there and $\lim_{x\to a}f(x)=f(a)$. Informally, there is no jump at that point.

## A derivative is a limiting slope

The average rate of change between $a$ and $a+h$ is a secant slope:

$$
\frac{f(a+h)-f(a)}h.
$$

If its limit exists as $h\to0$, that limit is the derivative:

$$
\boxed{f'(a)=\lim_{h\to0}\frac{f(a+h)-f(a)}h.}
$$

For $f(x)=x^2$:

$$
\frac{(a+h)^2-a^2}{h}=2a+h
\quad\Longrightarrow\quad f'(a)=2a.
$$

The derivative is the tangent slope and the coefficient of the best first-order approximation:

$$
f(a+h)=f(a)+f'(a)h+o(|h|).
$$

Here $o(|h|)$ denotes an error whose magnitude divided by $|h|$ tends to zero. At $a=1$, $(1+h)^2=1+2h+h^2$; the linear approximation omits the smaller $h^2$ term.

![Secant lines approach a tangent as the input difference shrinks; finer rectangle sums approximate a definite integral more closely.](../../figures/calculus-basics.png)

Differentiability implies continuity, but continuity does not imply differentiability. For $|x|$ at zero, the right slope is $1$ and the left slope is $-1$, so there is no single derivative.

## Calculation rules and why the chain rule appears

| Expression | Derivative |
| --- | --- |
| Constant $c$ | $0$ |
| $x^k$ | $kx^{k-1}$ where defined |
| $e^x$, $\log x$ | $e^x$, $1/x$ respectively |
| $\sin x$, $\cos x$ | $\cos x$, $-\sin x$ respectively |
| $f+g$ | $f'+g'$ |
| $fg$ | $f'g+fg'$ |
| $f/g$, when $g\ne0$ | $(f'g-fg')/g^2$ |
| $f(g(x))$ | $f'(g(x))g'(x)$ |

The chain rule multiplies two local rates: change in the outer function per change in its input, times change in that input per change in $x$.

**Worked example:** differentiate $(3x^2+1)^2$. The outer function squares its input, while the inner function is $3x^2+1$:

$$
\frac{d}{dx}(3x^2+1)^2=2(3x^2+1)\cdot6x=12x(3x^2+1).
$$

Similarly, $\frac{d}{dx}\log(1+x^2)=2x/(1+x^2)$. The derivative of the logarithm is evaluated at the inner expression, not at $x$ itself.

## Second derivatives and stationary points

The second derivative $f''$ describes how the slope changes. Positive $f''$ means the slope is increasing; negative $f''$ means it is decreasing.

An interior point with $f'(a)=0$ is **stationary**. For a twice continuously differentiable function:

- $f''(a)>0$ implies a strict local minimum.
- $f''(a)<0$ implies a strict local maximum.
- $f''(a)=0$ makes this test inconclusive.

At zero, $x^4$ has a minimum, $-x^4$ has a maximum, and $x^3$ has neither. All three have first and second derivatives equal to zero there.

A local minimum compares nearby values. A global minimum compares every value in the domain. Endpoints also need attention: a function can attain its minimum at an endpoint without a zero derivative.

## Integrals as accumulated change

A definite integral is the limit of sums of small contributions:

$$
\int_a^b f(x)\,dx
=\lim_{N\to\infty}\sum_{i=1}^N f(\xi_i)\Delta x,
\qquad\Delta x=\frac{b-a}{N},
$$

for continuous $f$ and sample points $\xi_i$ in the corresponding intervals. Contributions below the horizontal axis are negative; the integral is signed area.

The **fundamental theorem of calculus** connects accumulation to derivatives. If $f$ is continuous and $F'=f$, then:

$$
\frac{d}{dt}\int_a^t f(x)\,dx=f(t),\qquad
\int_a^b f(x)\,dx=F(b)-F(a).
$$

For example, $\int_0^1x^2\,dx=[x^3/3]_0^1=1/3$. The indefinite integral $\int x^2\,dx=x^3/3+C$ contains an arbitrary constant because differentiation removes constants.

**Going deeper:** substitution reverses the chain rule; integration by parts reverses the product rule:

$$
\int 2xe^{x^2}\,dx=e^{x^2}+C,\qquad
\int u\,dv=uv-\int v\,du.
$$

An improper integral over an infinite interval is itself a limit, for example $\int_0^\infty f(x)\,dx=\lim_{R\to\infty}\int_0^R f(x)\,dx$, when that limit exists.

## Going deeper with Taylor approximation

For a sufficiently smooth function near $a$, keep more local information:

$$
f(a+h)=f(a)+f'(a)h+\frac12f''(a)h^2+o(h^2).
$$

The constant gives the current value, the linear term gives slope, and the quadratic term gives curvature. For small $h$, $e^h\approx1+h+h^2/2$.

Taylor approximation is local. An accurate approximation near one point need not describe the function far from that point.

**CS229 connection:** differentiation turns a loss into an update direction. Integration later helps normalize continuous probability densities and calculate expectations.

## Practice

1. Calculate $\lim_{x\to2}(x^2-4)/(x-2)$ and explain why substituting $x=2$ first fails.
2. Differentiate $\log(1+x^2)$ and evaluate the derivative at $x=1$.
3. Evaluate $\int_0^1 2x\,dx$ and find an antiderivative of $2xe^{x^2}$.
4. Does $f'(a)=0$ and $f''(a)=0$ prove that $a$ is a minimum? Give counterexamples.

### Answers

1. The quotient equals $x+2$ away from $2$, so the limit is $4$. Direct substitution gives an undefined $0/0$ expression.
2. $2x/(1+x^2)$, which equals $1$ at $x=1$.
3. $[x^2]_0^1=1$; an antiderivative is $e^{x^2}$, with an arbitrary constant if writing the full family.
4. No: $-x^4$ has a maximum at zero and $x^3$ has neither a minimum nor a maximum.

**Further study:** [MIT's definitions and basic derivative rules](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/pages/1.-differentiation/part-a-definition-and-basic-rules/), [MIT single-variable calculus](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/).
