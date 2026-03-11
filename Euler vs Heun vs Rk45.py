import numpy as np
import matplotlib.pyplot as plt
import math
from scipy.integrate import solve_ivp

def euler(f, xspan, y0, steplength):
    stepcount=int((xspan[-1]-xspan[0])/steplength)
    xlist=np.zeros(stepcount+1)
    ylist=np.zeros(stepcount+1)
    xlist[0]=xspan[0]
    ylist[0]=y0

    for n in range(stepcount):
        ylist[n+1]=ylist[n]+steplength*f(xlist[n], ylist[n])
        xlist[n+1]=xlist[n]+steplength
    return xlist, ylist

def heun(f, xspan, y0, steplength):
    stepcount=int((xspan[-1]-xspan[0])/steplength)
    xlist=np.zeros(stepcount+1)
    ylist=np.zeros(stepcount+1)
    xlist[0]=xspan[0]
    ylist[0]=y0

    for n in range(stepcount):
        newpointy=ylist[n]+steplength*f(xlist[n], ylist[n])
        newpointslope=f(xlist[n]+steplength, newpointy)
        averageslope=((f(xlist[n], ylist[n])+newpointslope)/2)
        ylist[n+1]=ylist[n]+steplength*averageslope
        xlist[n+1]=xlist[n]+steplength
    return xlist, ylist

def f(t, y):
    return t * y

def exact(t):
    return math.e**(t**2 / 2)

#Setup:
xspan=[0, 1]
y0=1
steplength=0.01


#Euler
finalx1, finaly1= euler(f, xspan, y0, steplength)

#Heun
finalx2, finaly2 = heun(f, xspan, y0, steplength)

#Runge-Kutta
t_span=(0.0, 1.0)
y0=[1.0]
t_eval=np.linspace(t_span[0], t_span[1], 101)

sol = solve_ivp(
    f,
    t_span,
    y0,
    method='RK45',
    t_eval=t_eval,
    rtol=1e-6,
    atol=1e-9
)

finalx3, finaly3 = sol.t, sol.y[0]

#Actual
finalx4=finalx1
finaly4=[exact(n) for n in finalx4]


#Print table values
print("Euler Method")
print("  t     |       y\n---------------------")
for n in range(len(finalx1)):
    print(f" {finalx1[n]:4.2f}   |  {finaly1[n]:10.8f}")

print("Heun Method")
print("  t     |       y\n---------------------")
for n in range(len(finalx2)):
    print(f" {finalx2[n]:4.2f}   |  {finaly2[n]:10.8f}")

print("RK45 Method")
print("  t     |       y\n---------------------")
for t, y in zip(sol.t, sol.y[0]):
    print(f"{t:.2f}   |  {y:10.8f}")

print("Exact Values")
print("  t     |       y\n---------------------")
for n in range(len(finalx4)):
    print(f" {finalx4[n]:4.2f}   |  {finaly4[n]:10.8f}")

#Error Analysis 

error1=abs(float(finaly1[-1]-exact(1)))
error2=abs(float(finaly2[-1]-exact(1)))
error3=abs(float(finaly3[-1]-exact(1)))

print('\n Error at x=1')
print(f'{error1:10.8f}, {error2:10.8f}, {error3:10.8f}')

#Plots

colors=['r-o', 'b-o', 'g-o', 'm-o']
x_values=[finalx1, finalx2, finalx3, finalx4]
y_values=[finaly1, finaly2, finaly3, finaly4]
labels=['Euler', 'Heun', 'RK45', 'Exact Value']
figure, axes = plt.subplots(1, 5, figsize=(20, 4))
for x in range(5):
    if x<4:
        axes[x].plot(x_values[x], y_values[x], f'{colors[x]}', label=f'Method:{labels[x]}')
        axes[x].set_xlabel("$x$")
        axes[x].set_ylabel("$y(x)$")
        axes[x].set_title(f"{labels[x]} method")
        axes[x].legend()
    else:
        for y in range(len(x_values)):
            axes[x].plot(x_values[y], y_values[y], f'{colors[y]}', label=f'Method:{labels[y]}')
            axes[x].set_xlabel("$x$")
            axes[x].set_ylabel("$y(x)$")
            axes[x].set_title('All Method Comparison')
            axes[x].legend()

plt.tight_layout()
plt.show()
