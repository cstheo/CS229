# Vectors, Spaces, and Matrices

[Learning path](README.md) · Next: [Linear systems and rank](02-linear-systems-and-rank.md) · [中文版](../../zh/math-foundations/01-vectors-spaces-and-matrices.md)

**Goal:** understand the objects before calculating with them. A vector is an ordered collection of numbers; a matrix represents a linear transformation between vector spaces.

## From a number to a vector

A **scalar** is one number. A vector $v\in\mathbb R^n$ has $n$ real coordinates. We write vectors as columns:

$$
v=\begin{bmatrix}2\\1\end{bmatrix}\in\mathbb R^2.
$$

Geometrically, $v$ is a displacement: two units horizontally and one vertically. In an application, its coordinates might instead record two measurements. The algebra is the same.

Addition combines displacements; scalar multiplication changes their size and possibly their direction:

$$
\begin{bmatrix}2\\1\end{bmatrix}+\begin{bmatrix}-1\\3\end{bmatrix}
=\begin{bmatrix}1\\4\end{bmatrix},\qquad
2\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}4\\2\end{bmatrix}.
$$

Vectors can be added only when they have the same number of coordinates. The zero vector has every coordinate equal to zero.

## Linear combinations and span

A **linear combination** is a weighted sum $c_1v_1+\cdots+c_kv_k$. The coefficients may be any real numbers, including zero and negative numbers.

The **span** of these vectors is the set of every combination they can produce.

For $v=(1,2)^T$, the span of $v$ is the line through the origin along that vector. Adding $w=(2,4)^T$ does not enlarge it because $w=2v$.

By contrast, $e_1=(1,0)^T$ and $e_2=(0,1)^T$ span the whole plane:

$$
\begin{bmatrix}a\\b\end{bmatrix}=ae_1+be_2.
$$

**A new vector adds a direction only if the previous vectors cannot already produce it.**

## Independence basis and dimension

Vectors $v_1,\ldots,v_k$ are **linearly independent** when:

$$
c_1v_1+\cdots+c_kv_k=0
\quad\Longrightarrow\quad c_1=\cdots=c_k=0.
$$

Why use this definition? A nonzero choice of coefficients gives a redundant relationship. For example, $2v-w=0$ shows that $v,w$ above are dependent.

A **basis** spans the space and is independent. It supplies enough directions without redundancy. The **dimension** is the number of vectors in a basis, rather than the number of coordinates used to describe them.

The line $\{(t,2t):t\in\mathbb R\}$ lives inside $\mathbb R^2$ but has dimension one. One basis is $\{(1,2)^T\}$.

## What is a vector subspace

A subset $S$ of $\mathbb R^n$ is a subspace if it contains zero and is closed under vector addition and scalar multiplication. These conditions let us perform vector algebra without leaving $S$.

The line $y=2x$ is a subspace. The parallel line $y=2x+1$ is not: it misses the origin. A line segment through the origin is not a subspace either; multiplying an endpoint by two leaves the segment.

## A matrix as a transformation

For $A\in\mathbb R^{m\times n}$, the map $x\mapsto Ax$ takes $n$ input coordinates to $m$ output coordinates. If $a_j$ is column $j$:

$$
Ax=x_1a_1+\cdots+x_na_n.
$$

This identity makes the columns meaningful: $Ae_j=a_j$. Column $j$ tells you where the $j$-th input basis direction goes.

For example:

$$
A=\begin{bmatrix}1&2\\0&1\end{bmatrix},\qquad
A\begin{bmatrix}3\\1\end{bmatrix}
=3\begin{bmatrix}1\\0\end{bmatrix}+\begin{bmatrix}2\\1\end{bmatrix}
=\begin{bmatrix}5\\1\end{bmatrix}.
$$

The transformation is **linear** because $A(x+y)=Ax+Ay$ and $A(cx)=cAx$. A map $Ax+b$ with $b\ne0$ is affine; it includes a translation.

## Products and transpose

If $A$ is $m\times n$ and $B$ is $n\times p$, $AB$ is $m\times p$. It applies $B$ first, then $A$. Reversing the order generally changes the transformation, and may not even be defined.

The transpose exchanges rows and columns: $(A^T)_{ij}=A_{ji}$. Consequently:

$$
(AB)^T=B^TA^T,\qquad (Ax)^Ty=x^TA^Ty.
$$

The identity matrix $I$ leaves vectors unchanged. A square matrix has an inverse $A^{-1}$ when the transformation can be undone uniquely; Chapter 2 explains when this is possible.

## Going deeper: outer products, Hadamard products, and tensors

Deep learning relies on three additional array operations alongside ordinary matrix multiplication:

- **Outer product** $uv^T\in\mathbb R^{m\times n}$ (for $u\in\mathbb R^m, v\in\mathbb R^n$): always has rank at most $1$; every weight gradient $\bar z a^T$ in backpropagation and every LoRA update $BA=\sum_{k=1}^r b_k a_k^T$ is a sum of outer products.
- **Hadamard (elementwise) product** $(u\odot v)_i=u_i v_i$: used in activation backprop ($\bar a\odot\sigma'(z)$) and SwiGLU gating.
- **Tensors and batching:** real ML workloads stack examples and sequence positions into higher-order arrays such as $H\in\mathbb R^{B\times T\times d}$ (batch $\times$ sequence length $\times$ hidden dim), applying matrix multiplications over the trailing dimensions in parallel.

## Practice

1. Express $(3,-2)^T$ using the standard basis of $\mathbb R^2$.
2. Are $(1,2)^T$ and $(3,6)^T$ independent? What is their span's dimension?
3. Is $S=\{(x,y):x+y=1\}$ a subspace? Give one decisive reason.
4. For $A=\begin{bmatrix}1&2\\0&1\end{bmatrix}$, compute $Ae_2$ and $A(2,-1)^T$.

### Answers

1. $3e_1-2e_2$; the coefficients are the coordinates in this basis.
2. Dependent, because the second is three times the first. Their span is a line, with dimension one.
3. No: $(0,0)$ is not in $S$.
4. $Ae_2=(2,1)^T$, the second column. The other product is $(0,-1)^T$.

**Further study:** [MIT on independence, basis, and dimension](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/ax-b-and-the-four-subspaces/independence-basis-and-dimension/), [Stanford review, §§1–3.6](https://cs229.stanford.edu/section/cs229-linalg.pdf).
