# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 15:28:53 2026

@author: klaas
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ellipk, ellipe, ellipkm1
from scipy.ndimage import uniform_filter1d
import matplotlib

matplotlib.rcParams.update({'font.size': 15})

Rx = np.array([[ 1.,          0.,          0.        ],
               [ 0.,          0.98836741, -0.15208504],
               [ 0.,          0.15208504,  0.98836741]])
Ry = np.array([[-0.98056653,  0.,          0.19618685],
               [ 0.,          1.,          0.        ],
               [-0.19618685,  0.,         -0.98056653]])

def get_B(filename):
    
    file = open(filename,"r")
    
    Bx = []
    By = []
    Bz = []
    time =[]
    rotations = []
    
    for line in file:
        
        line_1 = line.replace("\n","")
        out = line.split("   ")
        Bx.append(float(out[7]))
        By.append(float(out[5]))
        Bz.append(float(out[3]))
        rotations.append(float(out[1]))
        time.append(float(out[0]))
        
    Bx = np.array(Bx)
    By = np.array(By)
    Bz = np.array(Bz)
    time =np.array(time)
    rotations = np.array(rotations)
    
    Bx = Bx - np.average(Bx[0:20])*np.ones(len(Bx))
    By = By - np.average(By[0:20])*np.ones(len(Bx))
    Bz = Bz - np.average(Bz[0:20])*np.ones(len(Bx))
    
    plot = False
    if plot == True:    
        plt.scatter(rotations*np.pi*5.01,np.sqrt(Bz**2+Bx**2+By**2),s=1)
        plt.plot(rotations*np.pi*5.01,np.sqrt(Bz**2+Bx**2+By**2),color = "k",lw = 0.5)
        plt.xlabel("Z-distance (cm)")
        plt.ylabel("Magnetic field strength (G)")
        
        plt.title(filename)
        plt.show()
        
        plt.scatter(rotations*np.pi*5.01,Bz,s=1,label = "Bz")
        plt.plot(rotations*np.pi*5.01,Bz,color = "k",lw = 0.5)
        plt.scatter(rotations*np.pi*5.01,Bx,s=1,label = "Bx")
        plt.plot(rotations*np.pi*5.01,Bx,color = "k",lw = 0.5)
        plt.scatter(rotations*np.pi*5.01,By,s=1,label = "By")
        plt.plot(rotations*np.pi*5.01,By,color = "k",lw = 0.5)
        plt.xlabel("Z-distance (cm)")
        plt.legend()
        plt.ylabel("Magnetic field strength (G)")
        
        plt.title(filename)
        plt.show()
    
    file.close()
    
    dist = rotations*np.pi*5.01
    
    return Bx,By,Bz,time,dist
    
    
def calibrateB(Bx,By,Bz):
    
    B = np.sqrt(Bx**2+By**2+Bz**2)
    B_smooth = uniform_filter1d(B, size=20)
    max_i = np.argmax(B_smooth)
    
    theta_x = np.arctan(By[max_i]/Bz[max_i])
    
    Rx = np.array([[1,0,0],
                   [0,np.cos(theta_x),-1*np.sin(theta_x)],
                   [0,np.sin(theta_x),np.cos(theta_x)]])
    
    B_max = np.array([Bx[max_i],By[max_i],Bz[max_i]])
    B_temp = Rx@B_max
    
    theta_y = -np.arctan2(Bx[max_i],Bz[max_i])
    
    Ry = np.array([[np.cos(theta_y),0,np.sin(theta_y)],
                   [0,1,0],
                   [-1*np.sin(theta_y),0,np.cos(theta_y)]])
    
    B_mat = np.stack([Bx, By, Bz], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal, By_cal, Bz_cal = B_cal[:, 0], B_cal[:, 1], B_cal[:, 2]
    
    return Bx_cal,By_cal,Bz_cal, Rx,Ry
    

def getbins(tuple_array,bins):
    
    # [(x1,y1),...(xn,yn)]
    
    out = np.zeros(len(bins))
    
    for i in range(len(tuple_array)):
        
        for k in range(len(bins)-1):
            
            count = 0
            tot = 0
            
            for j in range(len(tuple_array[i][0])):
        
                if bins[k]<= tuple_array[i][0][j] <= bins[k+1]:
                    
                    tot += tuple_array[i][1][j]
                    count += 1
            
            if count != 0:
                out[k] = tot/count
            
    return out
    

def theoretical_thick_B_onaxis(bins,I,N,w,d,D,x_max):
    
    X = bins-x_max
    
    Qpp = w/2 + (X+d/4)
    Qnp = w/2 - (X+d/4)
    Qpn = w/2 + (X-d/4)
    Qnn = w/2 - (X-d/4)
    Kpp = ( D + np.sqrt(D**2 + 4*Qpp**2))/( d + np.sqrt(d**2 + 4*Qpp**2))
    Knp = ( D + np.sqrt(D**2 + 4*Qnp**2))/( d + np.sqrt(d**2 + 4*Qnp**2))
    Kpn = ( D + np.sqrt(D**2 + 4*Qpn**2))/( d + np.sqrt(d**2 + 4*Qpn**2))
    Knn = ( D + np.sqrt(D**2 + 4*Qnn**2))/( d + np.sqrt(d**2 + 4*Qnn**2))
    
    H = I*N/(w*(D-d))  * ( Qpp*np.log(Kpp)+Qpn*np.log(Kpn)+
                          Qnp*np.log(Knp)+Qnn*np.log(Knn) )
    return H* (1e4) * (4 * np.pi* 1e-7)

uo = 4e-7*np.pi     # Permeability constant - units of H/m
al = lambda r, a: r/a               # Alpha = f(radius of measurement point, radius of loop)
be = lambda x, a: x/a               # Beta = f(axial distance to meas. point, radius of loop)
ga = lambda x, r: x/r               # Gamma = f(axial distance, radius to meas. point)
Q = lambda r, x, a: (1 + al(r,a))**2 + be(x,a)**2   # Q = f(radius, distance to meas. point, loop radius)
k = lambda r, x, a: np.sqrt(4*al(r,a)/Q(r,x,a))       # k = f(radius, distance to meas. point, loop radius)
K = lambda k: ellipk(k**2.0)          # Elliptic integral, first kind, as a function of k
E = lambda k: ellipe(k**2.0)          # Elliptic integral, second kind, as a function of k


def Baxial(i, a, x, Bo, u = uo):
    if a == 0:
        if x == 0:
            return 1e10
        else:
            return 0.0
    else:
        return Bo*a**3/(a**2 + x**2)**(1.5)
    

def Bx(i, a, x, r,Bo):
    if r == 0:
        if x == 0:
            return Bo         # central field
        else:
            return Baxial(i,a,x,Bo)   # axial field
    else:                          # axial component, any location
        return Bo*\
            (E(k(r,x,a))*((1.0-al(r,a)**2-be(x,a)**2)/(Q(r,x,a)-4*al(r,a))) + K(k(r,x,a)))\
            /np.pi/np.sqrt(Q(r,x,a))

def Br(i, a, x, r,Bo):
    if r == 0:
        return 0                   # no radial component on axis!
    else:                          # radial component, any location other than axis.
        return Bo*ga(x,r)*\
            (E(k(r,x,a))*((1.0+al(r,a)**2+be(x,a)**2)/(Q(r,x,a)-4*al(r,a))) - K(k(r,x,a)))\
            /np.pi/np.sqrt(Q(r,x,a))


def thin_offaxis(bins,I, R, x_max,Bo):
    X = np.abs(bins)*np.sin(47.4*np.pi/180)
    a = np.abs(bins)*np.cos(47.4*np.pi/180)
    H = np.zeros((len(bins), 2))

    for i in range(len(bins)):

        H[i,0] = Bx(I,R,a[i],X[i],Bo)
        H[i,1] = Br(I,R,a[i],X[i],Bo)


    return H[:,0]*1e4,H[:,1]*1e4
        
    
        
    

def main():
    
    Bx5,By5,Bz5,time5,dist5 = get_B("run5_4_22.txt")
    Bx6,By6,Bz6,time6,dist6 = get_B("run6_4_22.txt")
    Bx7,By7,Bz7,time7,dist7 = get_B("run7_4_22.txt")
    
    B_mat = np.stack([Bx5, By5, Bz5], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal5, By_cal5, Bz_cal5 ,R1,R2= calibrateB(Bx5,By5,Bz5)
    
    B_mat = np.stack([Bx6, By6, Bz6], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal6, By_cal6, Bz_cal6 ,R1,R2= calibrateB(Bx6,By6,Bz6)
    
    B_mat = np.stack([Bx7, By7, Bz7], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal7, By_cal7, Bz_cal7 ,R1,R2= calibrateB(Bx7,By7,Bz7)

    bins = np.linspace(0,60,60)
    binnedx = getbins([(dist5, Bx_cal5),(dist6, Bx_cal6),(dist7, Bx_cal7)], bins)

    binnedy = getbins([(dist5, By_cal5),(dist6, By_cal6),(dist7, By_cal7)], bins)
    binned = getbins([(dist5, Bz_cal5),(dist6, Bz_cal6),(dist7, Bz_cal7)], bins)
    
    plt.scatter(bins,binnedx)
    plt.scatter(bins,binnedy)
    plt.scatter(bins,binned)
    plt.show()
    xerr = np.ones(len(bins))*0.785
    yerr = np.ones(len(binned))*2.148
    
    max_i5 = np.argmax(Bx_cal5)
    max_i6 = np.argmax(Bx_cal6)
    max_i7 = np.argmax(Bx_cal7)
    
    d_max5 = dist5[max_i5]
    d_max6 = dist6[max_i6]
    d_max7 = dist6[max_i7]
    
    dist6 = dist6 - (0.6*d_max6-d_max5)
    dist7 = dist7 - (1.1*d_max7-d_max5)

    if False:

        plt.scatter(dist5- d_max5, Bx_cal5,label = r"Calibrated $B_{z,11}$",s= 0.5)
        plt.scatter(dist6- d_max5, Bx_cal6,label = r"Calibrated $B_{z,12}$",s= 0.5)
        plt.scatter(dist7- d_max5, Bx_cal7,label = r"Calibrated $B_{z,13}$",s= 0.5)
        plt.legend( fancybox=True, shadow=True,loc = "upper left")
        plt.xlim((3*min(dist5- d_max5),1.5*max(dist5- d_max5)))
        plt.xlabel(r"Off axis Position (cm)")
        plt.ylabel(r"$B_z$ (Gauss)")
        plt.show()

        X = np.linspace(0,30,60)
        Xp = np.linspace(-30,0,60)
        Hx_off,Hz_off =  thin_offaxis(X*1e-2, I= 1.4,x_max=0,R = 6.9*1e-2,Bo =uo*0.96/(6.9*1e-2/2)) #x_max=(d_max5-1)*1e-2

        print( max(binned))
        
        plt.plot(X,Hx_off* max(binned)/max(Hx_off),color = "b")
        plt.plot(Xp,Hx_off[::-1]* max(binned)/max(Hx_off),color = "b")
        #plt.plot(Xp,Hz_off,color = "r")
        #plt.plot(Xp,Hz_off[::-1],color = "r")
        plt.xlabel(r"Off axis position (cm)")
        plt.ylabel(r"$B_z$ (G)")
        plt.errorbar(bins-d_max5-2.2212,binned,xerr = xerr,yerr =yerr, color = "k",fmt="o", markersize=4)
        plt.show()

    

        plt.errorbar(bins-d_max5-2.2212,np.sqrt(binned**2+binnedy**2+binnedz**2),xerr = xerr,yerr =yerr, color = "k",fmt="s", markersize=4)
        plt.plot(X,Hx_off* max(binned)/max(Hx_off),color = "b")
        plt.plot(Xp,Hx_off[::-1]* max(binned)/max(Hx_off),color = "b")
        plt.xlabel(r"Off axis position (cm)")
        plt.ylabel(r"$B_z$ (G)")
        #plt.plot(Xp,Hz_off,color = "r")
        #plt.plot(Xp,Hz_off[::-1],color = "r")
        plt.show()

        H = Hx_off* max(binned)/max(Hx_off)


    if True:
        plt.scatter(dist5- d_max5, Bz_cal5,label = r"Calibrated $B_{z,8}$",s= 0.5)
        plt.scatter(dist6- d_max5, Bz_cal6,label = r"Calibrated $B_{z,9}$",s= 0.5)
        plt.scatter(dist7- d_max5, Bz_cal7,label = r"Calibrated $B_{z,10}$",s= 0.5)
        plt.legend( fancybox=True, shadow=True,loc = "upper left")
        plt.xlim((3*min(dist5- d_max5),1.5*max(dist5- d_max5)))
        plt.xlabel(r"On axis Position (cm)")
        plt.ylabel(r"$B_z$ (Gauss)")
        plt.show()
        
        #plt.scatter(bins-d_max5,binned, color = "k", s= 4,zorder=3)
        plt.errorbar(bins-d_max5,binned,xerr = xerr,yerr =yerr, color = "k",fmt="o", markersize=5)
        plt.plot(bins-d_max5,binned,lw = 0.5, color = "k",label = r"Binned $B_z$")
        
        H = theoretical_thick_B_onaxis(bins*1e-2, I= 1.4, N = 320, w = 2.1*1e-2,
                                d = 12.4*1e-2, D = 13.8*1e-2,x_max=(d_max5-1)*1e-2) 
        H = H* max(binned)/max(H)
        plt.plot(bins-d_max5,H, label = r"Theoretical $B_z$",color = 'b',zorder = 3)
        plt.legend()   
        plt.xlabel(r"On axis position (cm)")
        plt.ylabel(r"$B_z$ (G)")
        plt.show()
        
        
    mask1 = np.abs(binned)>0.5*max(binned)
    mask2 = H>0.5* max(H)
    H1 = H[mask2]
    Hp = np.concatenate(  (H1[::-1],H1[::-1]))
    bp = binned[mask1]
    L = min(len(Hp),len(bp))
    dBz = np.abs(Hp[:L]-bp[:L])
    percent_dif = dBz/Hp[:L] * 100
    print(Hp[:L])
    print(bp[:L])
    print(dBz)
    print(np.average(np.std(dBz)/Hp[:L]*100))

def main1():
    
    Bx5,By5,Bz5,time5,dist5 = get_B("run14_4_22.txt")
    Bx6,By6,Bz6,time6,dist6 = get_B("run15_4_22.txt")
    Bx7,By7,Bz7,time7,dist7 = get_B("run16_4_22.txt")
    
    B_mat = np.stack([Bx5, By5, Bz5], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal5, By_cal5, Bz_cal5 = B_cal[:, 0], B_cal[:, 1], B_cal[:, 2]
    
    B_mat = np.stack([Bx6, By6, Bz6], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal6, By_cal6, Bz_cal6 = B_cal[:, 0], B_cal[:, 1], B_cal[:, 2]
    
    B_mat = np.stack([Bx7, By7, Bz7], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal7, By_cal7, Bz_cal7 = B_cal[:, 0], B_cal[:, 1], B_cal[:, 2]

    bins = np.linspace(0,60,60)
    binned = getbins([(dist5, Bx_cal5),(dist6, Bx_cal6),(dist7, Bx_cal7)], bins)

    binnedy = getbins([(dist5, By_cal5),(dist6, By_cal6),(dist7, By_cal7)], bins)
    binnedz = getbins([(dist5, Bz_cal5),(dist6, Bz_cal6),(dist7, Bz_cal7)], bins)
    
    plt.scatter(bins,binned)
    plt.scatter(bins,binnedy)
    plt.scatter(bins,binnedz)
    plt.show()
    xerr = np.ones(len(bins))*0.785
    yerr = np.ones(len(binned))*2.148
    
    max_i5 = np.argmax(Bx_cal5)
    max_i6 = np.argmax(Bx_cal6)
    max_i7 = np.argmax(Bx_cal7)
    
    d_max5 = dist5[max_i5]
    d_max6 = dist6[max_i6]
    d_max7 = dist6[max_i7]
    
    dist6 = dist6 - (0.82*d_max6-d_max5)
    dist7 = dist7 - (1.42*d_max7-d_max5)

    if True:

        plt.scatter(dist5- d_max5, Bx_cal5,label = r"Calibrated $B_{z,11}$",s= 0.5)
        plt.scatter(dist6- d_max5, Bx_cal6,label = r"Calibrated $B_{z,12}$",s= 0.5)
        plt.scatter(dist7- d_max5, Bx_cal7,label = r"Calibrated $B_{z,13}$",s= 0.5)
        plt.legend( fancybox=True, shadow=True,loc = "upper left")
        plt.xlim((3*min(dist5- d_max5),1.5*max(dist5- d_max5)))
        plt.xlabel(r"Off axis Position (cm)")
        plt.ylabel(r"$B_z$ (Gauss)")
        plt.show()

        X = np.linspace(0,30,60)
        Xp = np.linspace(-30,0,60)
        Hx_off,Hz_off =  thin_offaxis(X*1e-2, I= 1.4,x_max=0,R = 6.9*1e-2,Bo =uo*0.96/(6.9*1e-2/2)) #x_max=(d_max5-1)*1e-2

        print( max(binned))
        
        plt.plot(X,Hx_off* max(binned)/max(Hx_off),color = "b")
        plt.plot(Xp,Hx_off[::-1]* max(binned)/max(Hx_off),color = "b")
        #plt.plot(Xp,Hz_off,color = "r")
        #plt.plot(Xp,Hz_off[::-1],color = "r")
        plt.xlabel(r"Off axis position (cm)")
        plt.ylabel(r"$B_z$ (G)")
        plt.errorbar(bins-d_max5-2.2212,binned,xerr = xerr,yerr =yerr, color = "k",fmt="o", markersize=4)
        plt.show()

    

        plt.errorbar(bins-d_max5-2.2212,np.sqrt(binned**2+binnedy**2+binnedz**2),xerr = xerr,yerr =yerr, color = "k",fmt="s", markersize=4)
        plt.plot(X,Hx_off* max(binned)/max(Hx_off),color = "b")
        plt.plot(Xp,Hx_off[::-1]* max(binned)/max(Hx_off),color = "b")
        plt.xlabel(r"Off axis position (cm)")
        plt.ylabel(r"$B_z$ (G)")
        #plt.plot(Xp,Hz_off,color = "r")
        #plt.plot(Xp,Hz_off[::-1],color = "r")
        plt.show()

        H = Hx_off* max(binned)/max(Hx_off)


    if False:
        plt.scatter(dist5- d_max5, Bz_cal5,label = r"Calibrated $B_{z,8}$",s= 0.5)
        plt.scatter(dist6- d_max5, Bz_cal6,label = r"Calibrated $B_{z,9}$",s= 0.5)
        plt.scatter(dist7- d_max5, Bz_cal7,label = r"Calibrated $B_{z,10}$",s= 0.5)
        plt.legend( fancybox=True, shadow=True,loc = "upper left")
        plt.xlim((3*min(dist5- d_max5),1.5*max(dist5- d_max5)))
        plt.xlabel(r"On axis Position (cm)")
        plt.ylabel(r"$B_z$ (Gauss)")
        plt.show()
        
        #plt.scatter(bins-d_max5,binned, color = "k", s= 4,zorder=3)
        plt.errorbar(bins-d_max5,binned,xerr = xerr,yerr =yerr, color = "k",fmt="o", markersize=5)
        plt.plot(bins-d_max5,binned,lw = 0.5, color = "k",label = r"Binned $B_z$")
        
        H = 1.25*theoretical_thick_B_onaxis(bins*1e-2, I= 0.953, N = 320, w = 2.1*1e-2,
                                d = 12.4*1e-2, D = 13.8*1e-2,x_max=(d_max5-1)*1e-2)
        
        plt.plot(bins-d_max5,H, label = r"Theoretical $B_z$",color = 'b',zorder = 3)
        plt.legend()   
        plt.xlabel(r"On axis position (cm)")
        plt.ylabel(r"$B_z$ (G)")
        plt.show()
        
        
    mask1 = np.abs(binned)>0.5*max(binned)
    mask2 = H>0.5* max(H)
    H1 = H[mask2]
    Hp = np.concatenate(  (H1[::-1],H1[::-1]))
    bp = binned[mask1]
    L = min(len(Hp),len(bp))
    dBz = np.abs(Hp[:L]-bp[:L])
    percent_dif = dBz/Hp[:L] * 100
    print(Hp[:L])
    print(bp[:L])
    print(dBz)
    print(np.average(np.std(dBz)/Hp[:L]*100))

def main2():
    
    Bx5,By5,Bz5,time5,dist5 = get_B("run20_4_22.txt")
    Bx6,By6,Bz6,time6,dist6 = get_B("run21_4_22.txt")
    Bx7,By7,Bz7,time7,dist7 = get_B("run19_4_22.txt")
    
    B_mat = np.stack([Bx5, By5, Bz5], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal5, By_cal5, Bz_cal5 ,R1,R2= calibrateB(Bx5,By5,Bz5)
    
    B_mat = np.stack([Bx6, By6, Bz6], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal6, By_cal6, Bz_cal6 ,R1,R2= calibrateB(Bx6,By6,Bz6)
    
    B_mat = np.stack([Bx7, By7, Bz7], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal7, By_cal7, Bz_cal7 ,R1,R2= calibrateB(Bx7,By7,Bz7)

    bins = np.linspace(0,60,60)
    binned = getbins([(dist5, Bz_cal5),(dist6, Bz_cal6),(dist7, Bz_cal7)], bins)

    binnedy = getbins([(dist5, By_cal5),(dist6, By_cal6),(dist7, By_cal7)], bins)
    binnedz = getbins([(dist5, Bx_cal5),(dist6, Bx_cal6),(dist7, Bx_cal7)], bins)
    
    plt.scatter(bins,binned)
    plt.scatter(bins,binnedy)
    plt.scatter(bins,binnedz)
    plt.show()
    xerr = np.ones(len(bins))*0.785
    yerr = np.ones(len(binned))*2.148
    
    max_i5 = np.argmax(Bz_cal5)
    max_i6 = np.argmax(Bz_cal6)
    max_i7 = np.argmax(Bz_cal7)
    
    d_max5 = dist5[max_i5]
    d_max6 = dist6[max_i6]
    d_max7 = dist6[max_i7]
    
    dist6 = dist6 - (1*d_max6-d_max5)
    dist7 = dist7 - (1*d_max7-d_max5)

    if True:

        plt.plot(dist5- d_max5, Bx_cal5,label = r"Calibrated $B_{z,11}$")#,s= 0.5)
        plt.plot(dist6- d_max5, Bx_cal6,label = r"Calibrated $B_{z,12}$")#,s= 0.5)
        plt.plot(dist7- d_max5, Bx_cal7,label = r"Calibrated $B_{z,13}$")#,s= 0.5)
        plt.legend( fancybox=True, shadow=True,loc = "upper left")
        plt.xlim((3*min(dist5- d_max5),1.5*max(dist5- d_max5)))
        plt.xlabel(r"Off axis Position (cm)")
        plt.ylabel(r"$B_z$ (Gauss)")
        plt.show()

        X = np.linspace(0,30,60)
        Xp = np.linspace(-30,0,60)
        Hx_off,Hz_off =  thin_offaxis(X*1e-2, I= 0.995,x_max=0,R = 6.9*1e-2,Bo =uo*0.96/(6.9*1e-2/2)) #x_max=(d_max5-1)*1e-2

        print( max(binned))
        
        plt.plot(X,Hx_off* max(binned)/max(Hx_off),color = "b")
        plt.plot(Xp,Hx_off[::-1]* max(binned)/max(Hx_off),color = "b")
        #plt.plot(Xp,Hz_off,color = "r")
        #plt.plot(Xp,Hz_off[::-1],color = "r")
        plt.xlabel(r"Off axis position (cm)")
        plt.ylabel(r"$B_z$ (G)")
        plt.errorbar(bins-d_max5-2.2212+27.6,binned,xerr = xerr,yerr =yerr, color = "k",fmt="o", markersize=4)
        plt.show()

    

        plt.errorbar(bins-d_max5-2.2212,np.sqrt(binned**2+binnedy**2+binnedz**2),xerr = xerr,yerr =yerr, color = "k",fmt="s", markersize=4)
        plt.plot(X,Hx_off* max(binned)/max(Hx_off),color = "b")
        plt.plot(Xp,Hx_off[::-1]* max(binned)/max(Hx_off),color = "b")
        plt.xlabel(r"Off axis position (cm)")
        plt.ylabel(r"$B_z$ (G)")
        #plt.plot(Xp,Hz_off,color = "r")
        #plt.plot(Xp,Hz_off[::-1],color = "r")
        plt.show()

        H = Hx_off* max(binned)/max(Hx_off)


    if False:
        plt.scatter(dist5- d_max5, Bz_cal5,label = r"Calibrated $B_{z,8}$",s= 0.5)
        plt.scatter(dist6- d_max5, Bz_cal6,label = r"Calibrated $B_{z,9}$",s= 0.5)
        plt.scatter(dist7- d_max5, Bz_cal7,label = r"Calibrated $B_{z,10}$",s= 0.5)
        plt.legend( fancybox=True, shadow=True,loc = "upper left")
        plt.xlim((3*min(dist5- d_max5),1.5*max(dist5- d_max5)))
        plt.xlabel(r"On axis Position (cm)")
        plt.ylabel(r"$B_z$ (Gauss)")
        plt.show()
        
        #plt.scatter(bins-d_max5,binned, color = "k", s= 4,zorder=3)
        plt.errorbar(bins-d_max5,binned,xerr = xerr,yerr =yerr, color = "k",fmt="o", markersize=5)
        plt.plot(bins-d_max5,binned,lw = 0.5, color = "k",label = r"Binned $B_z$")
        
        H = 1.25*theoretical_thick_B_onaxis(bins*1e-2, I= 0.953, N = 320, w = 2.1*1e-2,
                                d = 12.4*1e-2, D = 13.8*1e-2,x_max=(d_max5-1)*1e-2)
        
        plt.plot(bins-d_max5,H, label = r"Theoretical $B_z$",color = 'b',zorder = 3)
        plt.legend()   
        plt.xlabel(r"On axis position (cm)")
        plt.ylabel(r"$B_z$ (G)")
        plt.show()
        
        
    mask1 = np.abs(binned)>0.5*max(binned)
    mask2 = H>0.5* max(H)
    H1 = H[mask2]
    Hp = np.concatenate(  (H1[::-1],H1[::-1]))
    bp = binned[mask1]
    L = min(len(Hp),len(bp))
    dBz = np.abs(Hp[:L]-bp[:L])
    percent_dif = dBz/Hp[:L] * 100
    print(Hp[:L])
    print(bp[:L])
    print(dBz)
    print(np.average(np.std(dBz)/Hp[:L]*100))
 

def main3():
    
    Bx5,By5,Bz5,time5,dist5 = get_B("run20_4_22.txt")
    Bx6,By6,Bz6,time6,dist6 = get_B("run21_4_22.txt")
    
    B_mat = np.stack([Bx5, By5, Bz5], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal5, By_cal5, Bz_cal5 ,R1,R2= calibrateB(Bx5,By5,Bz5) #B_cal[:, 0]-3.55, B_cal[:, 1], B_cal[:, 2] - 8.8
    
    mags = np.sqrt(Bx_cal5**2 + By_cal5**2 + Bz_cal5**2)
    mask = mags > 75

    Bx_cal5[mask] = 0
    By_cal5[mask] = 0
    Bz_cal5[mask] = 0

    B_mat = np.stack([Bx6, By6, Bz6], axis=1)   # shape (N, 3)
    B_cal = (Ry @ Rx @ B_mat.T).T
    Bx_cal6, By_cal6, Bz_cal6 ,R1,R2= calibrateB(Bx6,By6,Bz6)#B_cal[:, 0], B_cal[:, 1], B_cal[:, 2]

    mags = np.sqrt(Bx_cal6**2 + By_cal6**2 + Bz_cal6**2)
    mask = mags > 75

    Bx_cal6[mask] = 0
    By_cal6[mask] = 0
    Bz_cal6[mask] = 0

    bins = np.linspace(0,60,60)
    binnedz = np.abs(getbins([(dist5, Bz_cal5),(dist6, Bz_cal6)], bins))

    binnedy = np.abs(getbins([(dist5, By_cal5),(dist6, By_cal6)], bins))
    binnedx = (getbins([(dist5, Bx_cal5),(dist6, Bx_cal6)], bins))

    
             
    
    plt.scatter(bins,binnedx)
    plt.scatter(bins,binnedy)
    plt.scatter(bins,binnedz)
    plt.show()
    xerr = np.ones(len(bins))*0.785
    yerr = np.ones(len(binnedz))*2.148
    
    max_i5 = np.argmax(Bz_cal5)
    max_i6 = np.argmax(Bz_cal6)
    
    d_max5 = dist5[max_i5]
    d_max6 = dist6[max_i6]
    
    dist6 = dist6 - 23.89
    dist5 = dist5 -37.73

    bins = bins -24

    if True:

        plt.scatter(dist5, Bz_cal5,label = r"Calibrated $B_{z,11}$")#,s= 0.5)
        plt.scatter(dist6, Bz_cal6,label = r"Calibrated $B_{z,12}$")#,s= 0.5)
        plt.legend( fancybox=True, shadow=True,loc = "upper left")
        plt.xlim((3*min(dist5- d_max5),1.5*max(dist5- d_max5)))
        plt.xlabel(r"Off axis Position (cm)")
        plt.ylabel(r"$B_z$ (Gauss)")
        plt.show()

        plt.scatter(dist5, Bx_cal5,label = r"Calibrated $B_{z,11}$")#,s= 0.5)
        plt.scatter(dist6, Bx_cal6,label = r"Calibrated $B_{z,12}$")#,s= 0.5)
        plt.legend( fancybox=True, shadow=True,loc = "upper left")
        plt.xlim((3*min(dist5- d_max5),1.5*max(dist5- d_max5)))
        plt.xlabel(r"Off axis Position (cm)")
        plt.ylabel(r"$B_z$ (Gauss)")
        plt.show()

        X = np.linspace(0,30,60)
        Xp = np.linspace(-30,0,60)
        Hx_off,Hz_off =  thin_offaxis(X*1e-2, I= 0.995,x_max=0,R = 6.9*1e-2,Bo =uo*0.96/(6.9*1e-2/2)) #x_max=(d_max5-1)*1e-2

        print( max(binnedz))
        
        plt.plot(X,Hx_off* max(binnedz)/max(Hx_off),color = "b",label = r"Claculated $B_z$")
        plt.plot(Xp,Hx_off[::-1]* max(binnedz)/max(Hx_off),color = "b")
        plt.xlabel(r"Distance (cm)")
        plt.ylabel(r"$B_z$ (G)")
        plt.errorbar(bins,binnedz,xerr = xerr,yerr =yerr, color = "k",fmt="o", markersize=4,label = r"Measured $B_z$")
        plt.legend()
        plt.show()

        plt.plot(X,Hz_off* max(binnedz)/max(Hx_off),color = "b",label = r"Claculated $B_\rho$")
        plt.plot(Xp,Hz_off[::-1]* max(binnedz)/max(Hx_off),color = "b")
        plt.errorbar(bins,np.sqrt(binnedx**2+binnedy**2),xerr = xerr,yerr =yerr, color = "k",fmt="o", markersize=4,label = r"Measured $B_\rho$")
        plt.xlabel(r"Distance (cm)")
        plt.ylabel(r"$B_z$ (G)")
        plt.legend()
        plt.show()

        plt.errorbar(bins,np.sqrt(binnedz**2+binnedy**2+binnedz**2),xerr = xerr,yerr =yerr, color = "k",fmt="s", markersize=4)
        plt.plot(X,Hx_off* max(binnedz)/max(Hx_off),color = "b")
        plt.plot(Xp,Hx_off[::-1]* max(binnedz)/max(Hx_off),color = "b")
        plt.xlabel(r"Distance (cm)")
        plt.ylabel(r"$B_z$ (G)")
        #plt.plot(Xp,Hz_off,color = "r")
        #plt.plot(Xp,Hz_off[::-1],color = "r")
        plt.show()

        H = Hx_off* max(binnedz)/max(Hx_off)

        
        
    mask1 = np.abs(binnedz)>0.5*max(binnedz)
    mask2 = H>0.5* max(H)
    H1 = H[mask2]
    Hp = np.concatenate(  (H1[::-1],H1[::-1]))
    bp = binnedz[mask1]
    L = min(len(Hp),len(bp))
    dBz = np.abs(Hp[:L]-bp[:L])
    percent_dif = dBz/Hp[:L] * 100
    print(Hp[:L])
    print(bp[:L])
    print(dBz)
    print(np.average(np.std(dBz)/Hp[:L]*100))
 
      
    
main()