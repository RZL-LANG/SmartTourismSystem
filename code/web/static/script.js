/**
 * 智慧旅游推荐系统 - 交互脚本
 * 阳光淡绿主题
 */

document.addEventListener('DOMContentLoaded', function() {
    console.log('🌿 智慧旅游推荐系统已启动');

    // 添加淡入动画
    document.querySelector('.container')?.classList.add('fade-in');

    // 初始化表单验证
    initFormValidation();

    // 添加滚动动画
    initScrollAnimation();
});

function initFormValidation() {
    const forms = document.querySelectorAll('form');
    forms.forEach(form => {
        form.addEventListener('submit', function(e) {
            const requiredFields = form.querySelectorAll('[required]');
            let isValid = true;

            requiredFields.forEach(field => {
                if (!field.value.trim()) {
                    isValid = false;
                    highlightField(field);
                } else {
                    removeHighlight(field);
                }
            });

            if (!isValid) {
                e.preventDefault();
                showNotification('请填写所有必填字段', 'error');
            }
        });
    });
}

function highlightField(field) {
    field.style.borderColor = '#ef476f';
    field.style.backgroundColor = '#fff5f5';
}

function removeHighlight(field) {
    field.style.borderColor = '';
    field.style.backgroundColor = '';
}

function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    const icons = { success: '✓', error: '✗', warning: '⚠', info: 'ℹ' };
    const colors = { success: '#06d6a0', error: '#ef476f', warning: '#ffb703', info: '#2d6a4f' };

    notification.innerHTML = `
        <div style="display: flex; align-items: center; gap: 12px;">
            <span style="font-size: 1.2rem;">${icons[type]}</span>
            <span>${message}</span>
        </div>
        <button style="background: none; border: none; font-size: 1.2rem; cursor: pointer; color: #999;">&times;</button>
    `;

    notification.style.cssText = `
        position: fixed;
        bottom: 20px;
        right: 20px;
        background: white;
        border-radius: 12px;
        padding: 12px 20px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.15);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        z-index: 10000;
        border-left: 4px solid ${colors[type]};
        animation: slideInRight 0.3s ease-out;
    `;

    document.body.appendChild(notification);

    setTimeout(() => {
        notification.style.animation = 'slideOutRight 0.3s ease-out';
        setTimeout(() => notification.remove(), 300);
    }, 3000);

    notification.querySelector('button').addEventListener('click', () => {
        notification.remove();
    });
}

function initScrollAnimation() {
    const elements = document.querySelectorAll('.stat-card, .feature-card, .algo-card, .attraction-card');

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.style.opacity = '1';
                entry.target.style.transform = 'translateY(0)';
            }
        });
    }, { threshold: 0.1 });

    elements.forEach(el => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(30px)';
        el.style.transition = 'all 0.5s ease-out';
        observer.observe(el);
    });
}

// 添加动画样式
const style = document.createElement('style');
style.textContent = `
    @keyframes slideInRight {
        from {
            transform: translateX(100%);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    @keyframes slideOutRight {
        from {
            transform: translateX(0);
            opacity: 1;
        }
        to {
            transform: translateX(100%);
            opacity: 0;
        }
    }
`;
document.head.appendChild(style);

window.showNotification = showNotification;